"""The 3D view on the car screen: when it is loaded, drawn, switched and given up on.

This module is light. The renderer, its models and the scene code load only when the driver
switches the view on, and are freed when it is switched off.

The comma's driving comes first. While there is little time to spare the view is drawn less often (pace.py), but
it stays. After an error the screen shows the normal camera view for a moment and the view starts again; only when that
does not help either does it stay off, and says why.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import time

from openpilot.starpilot.system.memory import used_here
from openpilot.starpilot.drive_state.forward import FORWARD_GEARS
from openpilot.starpilot.pine import settings
from openpilot.starpilot.pine.badge import MapBadge
from openpilot.starpilot.pine.button import SIZE, ViewButton, position
from openpilot.starpilot.pine.orbit import Orbit
from openpilot.starpilot.pine.pace import Pace
from openpilot.starpilot.system.starport.identity import LOG_DIR

NOTICE_NS = 8_000_000_000
AGAIN = 2.0  # s after an error until it is started again
TRIES, TRIES_WITHIN = 3, 60.0  # errors in so many seconds after which it stays off
SIGNS_EVERY = 0.2  # s between looks at the messages about signs
AWAY = 2.0  # s behind the music player after which the world is built anew
TELLS = 60.0  # s between two notes about how fast it is
READER_WAITS = 2.0  # s after the view opens before the camera reader starts loading

FAILED = "PINE Off: It Could Not Start"
REASON_LENGTH = 60  # shown under the notice, so a photo of the screen is enough to find the cause
LOG_NAME = "pine.txt"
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


class PineView:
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
    self._rear = None
    self._jetlink = jetlink  # its status, read off this thread; made when the view first opens
    self._watcher = settings.Watcher(path)
    self.shown = bool(self._watcher.choices["shown"])
    self.orbit = Orbit()
    self.button = ViewButton(native.rl, self.toggle)
    self.angle = ViewButton(native.rl, self.orbit.next_view, "orbit")
    self.map_switch = ViewButton(native.rl, self.toggle_map, "map")
    self.map_at: tuple[float, float] | None = None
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
    self.pace = Pace()
    self._errors: list[float] = []
    self._again = -1e9
    self._signs_at = self._told = -1e9
    self._drawn = 0
    self._vasm = None
    self._vasm_second = -1
    self._occupied: tuple = ()
    self._occupied_for = None
    self._arranged = self._arranged_from = self._cleared = None
    self.music = None  # the pill and the player (music.py), where the screen has music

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
    self._failed, self._errors, self._again = False, [], -1e9
    settings.write(self.path, shown=self.shown)
    if not self.shown:
      self.unload()

  def toggle_map(self) -> None:
    """The map sign: only what the cameras see, or the mapped roads too."""
    settings.write(self.path, roads=not self._watcher.choices["roads"])
    self._watcher.refresh()

  def stumble(self, reason: str) -> None:
    """After an error: the camera for a moment, then again. When that keeps failing, the camera until the next drive or until
    the driver presses the button."""
    now = self.clock()
    self.report(f"pine: {reason}")
    self.unload()
    self._errors = [at for at in self._errors if now - at < TRIES_WITHIN] + [now]
    self._again = now + AGAIN
    if self.playing:
      self.music.close_player()
    if len(self._errors) >= TRIES:
      self._failed = True
      self.notice = FAILED, int(now * 1e9) + NOTICE_NS, reason[:REASON_LENGTH]

  def unload(self) -> None:
    renderer, self._renderer, self._world = self._renderer, None, None
    spot, self._spot = self._spot, None
    nearby, self._nearby, self._asked = self._nearby, None, None
    reader, self._reader = self._reader, None
    recorder, self._recorder = self._recorder, None
    self._texture, self._last, self.pace = 0, None, Pace()
    if self._jetlink is not None:
      self._jetlink.set_enabled(False)
    for resource in (reader, recorder, renderer, spot, nearby):
      if resource is not None:
        try:
          resource.close()
        except Exception as error:
          self.report(f"pine: {type(resource).__name__} did not close: {error}")

  close = unload

  def _load_renderer(self, width: int, height: int):
    from openpilot.starpilot.pine.renderer import Renderer
    from openpilot.starpilot.pine.world import World
    return Renderer(width, height, report=self.report), World()

  def _start_reader(self, cameras: bool, larger: bool, roads: bool):
    from openpilot.starpilot.pine.sense.client import CameraReader
    return CameraReader(cameras=cameras, larger=larger, roads=roads, report=self.report)

  @staticmethod
  def _start_recorder():
    from openpilot.starpilot.pine.record import Recorder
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
    if (choose := getattr(self._reader, "use_map", None)) is not None:
      choose(choices["roads"])
    report = self._reader.read(now)
    if report is not None:
      self._recorder.keep({key: report[key] for key in ("age", "lines", "things", "walls", "map") if key in report}, self.orbit.view, self.orbit.turn)
    return report

  @staticmethod
  def _find_nearby(ui):
    from openpilot.starpilot.pine.nearby import NearbyVehicles
    return NearbyVehicles() if NearbyVehicles.supported(getattr(ui, "CP", None)) else None

  # One frame

  def prepare(self, state) -> None:
    """Draw the scene into its own texture, before the frame's render target is bound."""
    now = self.clock()
    self._watcher.poll(now)
    ui = self.native.ui_state
    if not ui.started:
      self._failed, self._errors = False, []  # the next drive starts anew
    if not self.active or not ui.started or now < self._again:
      if self._renderer is not None:
        self.unload()
      return
    if self._renderer is not None and self.playing:
      self._sense(now)  # the camera reader goes on, so that everything is there on the way back
      if self._last is not None and now - self._last > AWAY:
        self._world, self._last = type(self._world)(), None
        self._world.orbit = self.orbit
      return
    if self._renderer is not None and not self.pace.due(now):
      return  # the last picture stays for this frame
    try:
      if self._renderer is None:
        self._renderer, self._world = self._load(*self.render_size)
        self._world.orbit = self.orbit
        self._started_at, self._last, self._drawn, self._told = now, None, 0, now
      if self._nearby is None and (cp := getattr(ui, "CP", None)) is not None and cp is not self._asked:
        self._nearby, self._asked = self._find_nearby(ui), cp  # the car is often not known yet when the view opens
      self._world.every = self.pace.road_every
      scene = self._observe(ui, state, now)
      self._texture = self._renderer.draw(scene)
    except Exception as error:
      self.stumble(f"{type(error).__name__}: {error}")
      return
    done = self.clock()
    self._drawn += 1
    if self._drawn > 2:  # the first ones include loading
      self.pace.took(done - now, done)
    if done - self._told >= TELLS:
      self.report(f"pine: drawn {self._drawn / (done - self._told):.1f}/s in {self.pace.work * 1000:.0f} ms each, screen {1 / self.pace.interval:.0f}/s, " +
                  f"memory {used_here():.0f} MB")
      self._told, self._drawn = done, 3

  def _observe(self, ui, state, now: float):
    sm, now_ns, after = ui.sm, self._now_ns(), ui.started_frame
    message = self.native.display_message
    interval = 0.05 if self._last is None else now - self._last
    self._last = now
    car = message(sm, "carState", now_ns, after_frame=after)
    speed = float(car.vEgo) if car is not None else self._world.speed
    model = message(sm, "modelV2", now_ns, after_frame=after)
    if model is not None:
      stamp = int(sm.logMonoTime["modelV2"])
      model, self._model_stamp = (model if stamp != self._model_stamp else None), stamp
    radar = message(sm, "radarState", now_ns, after_frame=after)
    if now - self._signs_at >= SIGNS_EVERY:
      self._signs_at = now
      self._read_signs(ui, now_ns, after, speed, state)
    sides = self._beside(car, now_ns)
    others = self._nearby.read(now) if self._nearby is not None else ()
    sense = self._sense(now)
    self._world.mapped.on = self._watcher.choices["roads"]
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

  def draw(self) -> bool:
    """Put the finished picture on the screen; False leaves the camera view to draw as usual."""
    if not self.showing:
      return False
    if self.playing:
      return True  # the player comes with the buttons, over everything
    rl, (width, height) = self.native.rl, self.render_size
    texture = rl.Texture(self._texture, width, height, 1, 7)
    rl.draw_texture_pro(texture, rl.Rectangle(0, 0, width, -height), rl.Rectangle(0, 0, *self.viewport), rl.Vector2(0, 0), 0.0, rl.WHITE)
    return True

  @property
  def showing(self) -> bool:
    """Whether the next frame shows a finished picture of it."""
    return bool(self._texture) and self.active

  @property
  def playing(self) -> bool:
    """Whether the music player covers it."""
    return self.music is not None and self.music.open

  def arrange(self, customization: dict) -> dict:
    """The driver's layout as it is drawn over the 3D view (arrange.py), worked out once per saved layout."""
    if customization is not self._arranged_from:
      from openpilot.starpilot.pine.arrange import arranged, cleared
      self._arranged, self._cleared, self._arranged_from = arranged(customization, self.viewport), cleared(customization), customization
    return self._cleared if self.playing else self._arranged

  def _play(self, draw: Callable[[], None]) -> None:
    """Music is never worth the picture of the road: after an error there is none until the next connection."""
    try:
      draw()
    except Exception as error:
      self.report(f"pine: music: {type(error).__name__}: {error}")
      self.music.close_player()
      self.music = None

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
    """Whether the mapped roads are used: red not at all, yellow because they do not fit what is seen, green yes, gray switched off."""
    self.map_at = None
    if self.active and self._world is not None and self._watcher.choices["map"]:
      mapped = self._world.mapped
      self.map_at = self.badge.draw(self.viewport, mapped.state, self._widgets(state.customization), mapped.why)
    if self.active and self._world is not None:
      status = self._read_jetlink()
      if status is not None and status.state != "off":
        self.badge.draw_jetlink(self.viewport, status.text, status.problem, self._widgets(state.customization))
      if self._watcher.choices["rear"]:
        if self._rear is None:
          from openpilot.starpilot.pine.rear.status import StatusFeed
          self._rear = StatusFeed()
        self.badge.draw_rear(self.viewport, *self._rear.read(time.monotonic()), self._widgets(state.customization))

  def _read_jetlink(self):
    if self._jetlink is None:
      from openpilot.starpilot.models.jetlink_status import JetlinkStatusFeed
      self._jetlink = JetlinkStatusFeed()
    self._jetlink.set_enabled(True)
    return self._jetlink.snapshot()

  def draw_button(self, state) -> None:
    if self.playing:
      self.at = self.angle_at = self.map_at = None
      self._play(lambda: self.music.draw_player(state))
      return
    self.draw_badge(state)
    if self.music is not None and self.showing and state.alert.size == "none":
      self._play(self.music.draw_pill)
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
    """The buttons; True while one of them owns the gesture."""
    if self.music is not None and self.showing and self.music.touch(kind, x, y):
      return True
    return (self.button.touch(kind, x, y, self.at) or self.angle.touch(kind, x, y, self.angle_at) or
            self.map_switch.touch(kind, x, y, self.map_at))

  def drag(self, kind: str, x: float, y: float) -> bool:
    """A finger anywhere else on the 3D view turns it."""
    if not self.showing:
      self.orbit.release()
      return False
    return self.orbit.drag(kind, x, y, self.viewport)

  def cancel_touch(self) -> None:
    if self.music is not None:
      self.music.cancel()
    self.button.cancel()
    self.angle.cancel()
    self.map_switch.cancel()
    self.orbit.release()

  def hide(self) -> None:
    """Parked: no button and nothing loaded."""
    self.at = self.angle_at = self.map_at = None
    self.cancel_touch()
    if self.playing:
      self.music.close_player()
    if self._renderer is not None:
      self.unload()
