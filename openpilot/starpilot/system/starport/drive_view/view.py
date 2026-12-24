"""The 3D view on the car screen: when it is loaded, drawn, switched and given up on.

This module is light. The renderer, its models and the scene code load only when the driver
switches the view on, and are freed when it is switched off.

The comma's driving comes first, so the view quits by itself: any error, or a renderer that
cannot keep up, returns the screen to the normal camera view and says so.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import time

from openpilot.starpilot.drive_state.forward import FORWARD_GEARS
from openpilot.starpilot.system.starport.drive_view import settings
from openpilot.starpilot.system.starport.drive_view.badge import MapBadge
from openpilot.starpilot.system.starport.drive_view.button import SIZE, ViewButton, position
from openpilot.starpilot.system.starport.drive_view.orbit import Orbit
from openpilot.starpilot.system.starport.identity import LOG_DIR

NOTICE_NS = 8_000_000_000
# Switching back to the camera: this many seconds in a row slower than either limit.
SLOW_SECONDS = 6.0
SLOW_FRAME = 0.030  # s of work for one 3D frame
SLOW_INTERVAL = 0.110  # s between frames; the camera delivers one every 0.050 s
READER_WAITS = 2.0  # s after the view opens before the camera reader starts loading
SETTLE_SECONDS = 3.0  # the first seconds include loading

FAILED = "3D View Off: It Could Not Start"
SLOW = "3D View Off: The comma Is Busy"
REASON_LENGTH = 60  # shown under the notice, so a photo of the screen is enough to find the cause
LOG_NAME = "drive_view.txt"
LOG_BYTES = 64 << 10


def keep(text: str, path: Path | None = None) -> None:
  """To the renderer's log, which every reconnect replaces, and to a small one that stays. Both are in the Android Auto logs download."""
  print(text, flush=True)
  path = path or LOG_DIR / LOG_NAME
  try:
    old = path.stat().st_size if path.exists() else 0
    with open(path, "a" if old < LOG_BYTES else "w") as handle:
      handle.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
  except OSError:
    pass


class DriveView:
  def __init__(self, native, viewport, *, render_size=None, fonts=None, path=None, report: Callable[[str], None] | None = None,
               load: Callable | None = None, read_cameras: Callable | None = None, record: Callable | None = None, jetlink=None,
               clock: Callable[[], float] = time.monotonic, now_ns: Callable[[], int] = time.monotonic_ns):
    self.native, self.viewport = native, viewport
    self.render_size = render_size or viewport
    self.path, self.clock, self._now_ns = path, clock, now_ns
    self.report = report or keep
    self._load = load or self._load_renderer
    self._read_cameras = read_cameras or self._start_reader
    self._record = record or self._start_recorder
    self._jetlink = jetlink  # its status, read off this thread; made when the view first opens
    self._watcher = settings.Watcher(path)
    self.shown = bool(self._watcher.choices["shown"])
    self.orbit = Orbit()
    self.button = ViewButton(native.rl, self.toggle)
    self.angle = ViewButton(native.rl, self.orbit.next_view, "orbit")
    self.badge = MapBadge(native.rl, fonts, getattr(native, "font_role", None))
    # Where each button was last drawn, or None while hidden.
    self.at: tuple[float, float] | None = None
    self.angle_at: tuple[float, float] | None = None
    self.notice: tuple[str, int, str] | None = None
    self._renderer = self._world = self._spot = self._nearby = self._asked = self._reader = self._recorder = None
    self._texture = 0
    self._failed = False
    self._reader_choices = (False, False, False)
    self._last: float | None = None
    self._model_stamp = 0
    self._started_at = 0.0
    self._slow_since: float | None = None
    self._work = self._interval = 0.0
    self._vasm = None
    self._vasm_second = -1
    self._occupied: tuple = ()
    self._occupied_for = None

  # Switching

  @property
  def enabled(self) -> bool:
    return self._watcher.choices["enabled"]

  @property
  def active(self) -> bool:
    return self.shown and self.enabled and not self._failed

  def toggle(self) -> None:
    """The on-screen button."""
    if not self.enabled:
      return
    self.shown = not self.active
    self._failed = False
    settings.write(self.path, shown=self.shown)
    if not self.shown:
      self.unload()

  def give_up(self, notice: str, reason: str) -> None:
    """Back to the camera until the driver presses the button again."""
    self.report(f"drive view: {reason}")
    self._failed, self.shown = True, False
    self.notice = notice, int(self.clock() * 1e9) + NOTICE_NS, reason[:REASON_LENGTH]
    settings.write(self.path, shown=False)
    self.unload()

  def unload(self) -> None:
    renderer, self._renderer, self._world = self._renderer, None, None
    spot, self._spot = self._spot, None
    nearby, self._nearby, self._asked = self._nearby, None, None
    reader, self._reader = self._reader, None
    recorder, self._recorder = self._recorder, None
    self._texture, self._last, self._slow_since = 0, None, None
    if self._jetlink is not None:
      self._jetlink.set_enabled(False)
    for resource in (reader, recorder, renderer, spot, nearby):
      if resource is not None:
        try:
          resource.close()
        except Exception as error:
          self.report(f"drive view: {type(resource).__name__} did not close: {error}")

  close = unload

  def _load_renderer(self, width: int, height: int):
    from openpilot.starpilot.system.starport.drive_view.renderer import Renderer
    from openpilot.starpilot.system.starport.drive_view.world import World
    return Renderer(width, height, report=self.report), World()

  def _start_reader(self, cameras: bool, larger: bool, roads: bool):
    from openpilot.starpilot.system.starport.drive_view.sense.client import CameraReader
    return CameraReader(cameras=cameras, larger=larger, roads=roads, report=self.report)

  @staticmethod
  def _start_recorder():
    from openpilot.starpilot.system.starport.drive_view.record import Recorder
    return Recorder()

  def _sense(self, now: float) -> dict | None:
    """The camera reader's newest report. It runs apart from this screen, so that it can never hold it up."""
    choices = self._watcher.choices
    wanted = (choices["cameras"], choices["larger"], choices["map"])
    if self._reader is not None and self._reader_choices != wanted:
      self._reader.close()
      self._reader = None
    if not (choices["cameras"] or choices["map"]) or now - self._started_at < READER_WAITS:
      return None
    if self._reader is None:
      self._reader, self._reader_choices = self._read_cameras(*wanted), wanted
      self._recorder = self._recorder or self._record()
    report = self._reader.read(now)
    if report is not None:
      self._recorder.keep({key: report[key] for key in ("age", "lines", "things", "map") if key in report}, self.orbit.view, self.orbit.turn)
    return report

  @staticmethod
  def _find_nearby(ui):
    from openpilot.starpilot.system.starport.drive_view.nearby import NearbyVehicles
    return NearbyVehicles() if NearbyVehicles.supported(getattr(ui, "CP", None)) else None

  # One frame

  def prepare(self, state) -> None:
    """Draw the scene into its own texture, before the frame's render target is bound."""
    now = self.clock()
    self._watcher.poll(now)
    ui = self.native.ui_state
    if not self.active or not ui.started:
      if self._renderer is not None:
        self.unload()
      return
    try:
      if self._renderer is None:
        self._renderer, self._world = self._load(*self.render_size)
        self._world.orbit = self.orbit
        self._started_at, self._last = now, None
        self._work = self._interval = 0.0
      if self._nearby is None and (cp := getattr(ui, "CP", None)) is not None and cp is not self._asked:
        self._nearby, self._asked = self._find_nearby(ui), cp  # the car is often not known yet when the view opens
      scene = self._observe(ui, state, now)
      self._texture = self._renderer.draw(scene)
    except Exception as error:
      self.give_up(FAILED, f"{type(error).__name__}: {error}")
      return
    self._pace(now, self.clock())

  def _observe(self, ui, state, now: float):
    sm, now_ns, after = ui.sm, self._now_ns(), ui.started_frame
    message = self.native.display_message
    interval = 0.05 if self._last is None else now - self._last
    self._interval += 0.05 * (interval - self._interval) if self._last is not None else 0.05 - self._interval
    self._last = now
    car = message(sm, "carState", now_ns, after_frame=after)
    speed = float(car.vEgo) if car is not None else self._world.speed
    model = message(sm, "modelV2", now_ns, after_frame=after)
    if model is not None:
      stamp = int(sm.logMonoTime["modelV2"])
      model, self._model_stamp = (model if stamp != self._model_stamp else None), stamp
    radar = message(sm, "radarState", now_ns, after_frame=after)
    self._read_signs(ui, now_ns, after, speed, state)
    sides = self._beside(car, now_ns)
    others = self._nearby.read(now) if self._nearby is not None else ()
    sense = self._sense(now)
    return self._world.update(
      interval, speed=speed, sense=sense, sense_age=now - sense["at"] if sense is not None else 0.0, model=model,
      lead=self._world.read_lead(radar) if radar is not None else None, others=others, beside=sides,
      blinkers=(bool(car.leftBlinker), bool(car.rightBlinker)) if car is not None else (False, False),
      braking=bool(car.brakePressed) or bool(getattr(state, "brake_lights", False)) if car is not None else False,
      active=bool(state is not None and (state.engaged or state.lateral_active)),
      parked=car is not None and (bool(car.parkingBrake) or car.gearShifter == "reverse"))

  def _read_signs(self, ui, now_ns: int, after: int, speed: float, state) -> None:
    from openpilot.starpilot.speed_limits.vision.stop_observation import read_stop_evidence
    pair = self.native.clock_pair_ns()
    if pair is None:
      return
    sm = ui.sm
    drive = int(sm["deviceState"].startedMonoTime)
    self._world.read_stop_sign(read_stop_evidence(sm, now_ns=pair[0], now_boot_ns=pair[1], drive_id=drive, after_frame=after), speed)
    service = "slcVisionObservation"
    if not sm.seen[service] or int(sm.recv_frame[service]) <= after:
      return
    vision = sm[service].vision
    if str(vision.status) == "valid" and int(vision.validUntilMonoTime) > now_ns:
      self._world.read_speed_sign(float(vision.speedMps), int(vision.episode), bool(ui.is_metric))

  def _beside(self, car, now_ns: int) -> tuple[bool, bool]:
    """A car beside, from the car's own blind-spot monitor or StarPilot's V-ASM when that is on."""
    if car is None:
      return False, False
    left, right = bool(car.leftBlindspot), bool(car.rightBlindspot)
    native = self.native
    if getattr(native, "pip_warning", None) is None:
      return left, right
    seconds = now_ns // 1_000_000_000
    if self._vasm_second != seconds:
      self._vasm_second, self._vasm = seconds, native.read_vasm(native.ui_state.params)
    vasm, pair = self._vasm, native.clock_pair_ns()
    on = (vasm.readable and vasm.valid and vasm.preferences.enabled and pair is not None and car.canValid and car.gearShifter in FORWARD_GEARS)
    if on and self._spot is None:
      self._spot = native.pip_warning()
    if self._spot is not None:
      seen = self._spot.sample(enabled=on, settings_fingerprint=vasm.fingerprint if on else "",
                               now_mono_ns=pair[0] if pair is not None else 0, now_boot_ns=pair[1] if pair is not None else 0)
      left, right = left or seen[0], right or seen[1]
    return left, right

  def _pace(self, began: float, done: float) -> None:
    self._work += 0.05 * (done - began - self._work)
    if done - self._started_at < SETTLE_SECONDS or self._work <= SLOW_FRAME and self._interval <= SLOW_INTERVAL:
      self._slow_since = None
    elif self._slow_since is None:
      self._slow_since = done
    elif done - self._slow_since >= SLOW_SECONDS:
      self.give_up(SLOW, f"too slow, {self._work * 1000:.0f} ms of work and {self._interval * 1000:.0f} ms between frames")

  def draw(self) -> bool:
    """Put the finished picture on the screen; False leaves the camera view to draw as usual."""
    if not self._texture or not self.active:
      return False
    rl, (width, height) = self.native.rl, self.render_size
    texture = rl.Texture(self._texture, width, height, 1, 7)
    rl.draw_texture_pro(texture, rl.Rectangle(0, 0, width, -height), rl.Rectangle(0, 0, *self.viewport), rl.Vector2(0, 0), 0.0, rl.WHITE)
    return True

  # The button

  def _widgets(self, customization) -> tuple:
    """Where the layout's other enabled widgets are; worked out once per saved layout."""
    if customization is not self._occupied_for:
      boxes = []
      for key, placed in customization["layouts"]["large"].items():
        if key == "car_exit" or not isinstance(placed, dict) or placed.get("enabled") is not True:
          continue
        try:
          width, height = ((placed["width"], placed["height"]) if "width" in placed else self.native.widget_size(customization, "large", key))
          boxes.append((float(placed["x"]), float(placed["y"]), float(width), float(height)))
        except (KeyError, TypeError, ValueError):
          continue
      self._occupied, self._occupied_for = tuple(boxes), customization
    return self._occupied

  def draw_badge(self, state) -> None:
    """Whether the mapped roads are used: red not at all, yellow because they do not fit what is seen, green yes."""
    if self.active and self._world is not None and self._watcher.choices["map"]:
      mapped = self._world.mapped
      self.badge.draw(self.viewport, mapped.state, self._widgets(state.customization), mapped.why)
    if self.active and self._world is not None:
      status = self._read_jetlink()
      if status is not None and status.state != "off":
        self.badge.draw_jetlink(self.viewport, status.text, status.problem, self._widgets(state.customization))

  def _read_jetlink(self):
    if self._jetlink is None:
      from openpilot.starpilot.models.jetlink_status import JetlinkStatusFeed
      self._jetlink = JetlinkStatusFeed()
    self._jetlink.set_enabled(True)
    return self._jetlink.snapshot()

  def draw_button(self, state) -> None:
    self.draw_badge(state)
    if not self.enabled:
      self.at = self.angle_at = None
      return
    placed = state.customization["layouts"]["large"].get("car_exit")
    exit_at = (placed["x"], placed["y"]) if placed is not None and placed.get("enabled") is True else None
    self.at = position(exit_at, self.viewport, self._widgets(state.customization))
    opacity = (placed or {}).get("opacity", 75) / 100
    self.button.draw(self.at, self.active, opacity)
    self.angle_at = None
    if self.active:
      taken = (*self._widgets(state.customization), *((*spot, *SIZE) for spot in (self.at, exit_at) if spot is not None))
      self.angle_at = position(self.at, self.viewport, taken)
      self.angle.draw(self.angle_at, self.orbit.moved or self.orbit.view != 0, opacity)

  def touch(self, kind: str, x: float, y: float) -> bool:
    """The two buttons; True while one of them owns the gesture."""
    return self.button.touch(kind, x, y, self.at) or self.angle.touch(kind, x, y, self.angle_at)

  def drag(self, kind: str, x: float, y: float) -> bool:
    """A finger anywhere else on the 3D view turns it."""
    if not self._texture or not self.active:
      self.orbit.release()
      return False
    return self.orbit.drag(kind, x, y, self.viewport)

  def cancel_touch(self) -> None:
    self.button.cancel()
    self.angle.cancel()
    self.orbit.release()

  def hide(self) -> None:
    """Parked: no button and nothing loaded."""
    self.at = self.angle_at = None
    self.cancel_touch()
    if self._renderer is not None:
      self.unload()
