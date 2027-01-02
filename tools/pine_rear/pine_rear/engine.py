"""Puts it all together: camera, detector, lane lines, calibration, and the comma. The window only shows what this knows."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
import math
from pathlib import Path
import threading
import time
import traceback

import cv2
import numpy as np

from openpilot.starpilot.pine.sense.eyes import Looking
from openpilot.starpilot.pine.sense.paint import Picture
from openpilot.starpilot.pine.sense.place import Level
from pine_rear import detector as detectors
from pine_rear.calibrate import Calibrator
from pine_rear.camera import Live, Recording, cameras, likely
from pine_rear.eyes import RearEyes
from pine_rear.lens import Redraw, camera
from pine_rear.link import Link, State
from pine_rear.record import Recorder
from pine_rear.saved import Saved, recordings

ROAD_EVERY = 3  # pictures between two looks at the lane lines
LONGEST = 1.0  # s between two pictures, after which everything that was known is old
CAR_LATE = 0.01  # s after which the comma's word on the car's speed arrives
SAVE_EVERY = 20.0  # s
SPARE = math.radians(2)  # inside the picture's edge, from where a car is surely seen


class Motion:
  """How the car moved lately: speed and turning as the comma told them."""

  def __init__(self):
    self._told: deque[tuple[float, float, float]] = deque(maxlen=200)

  def add(self, at: float, speed: float, turn: float) -> None:
    if math.isfinite(speed) and math.isfinite(turn) and abs(speed) < 90 and abs(turn) < 3:
      self._told.append((at, speed, turn))

  def between(self, first: float, last: float) -> tuple[float, float]:
    """The middle of both over that time; standing still when nothing was heard for a while."""
    told = [one for one in self._told if first - 0.06 <= one[0] <= last + 0.06]
    if told:
      return sum(one[1] for one in told) / len(told), sum(one[2] for one in told) / len(told)
    if self._told and abs(last - self._told[-1][0]) < 0.6:
      return self._told[-1][1:]
    return 0.0, 0.0

  def known(self, now: float) -> bool:
    return bool(self._told) and now - self._told[-1][0] < 0.6


@dataclass
class View:
  """One moment, for the screen."""
  y: np.ndarray | None = None
  uv: np.ndarray | None = None
  camera: object = None
  boxes: list = field(default_factory=list)  # left, top, right, bottom and number
  cars: list = field(default_factory=list)  # as the comma is told them
  lines: list = field(default_factory=list)  # each line's places in the picture, and its style
  speed: float = 0.0
  rate: float = 0.0  # pictures a second
  hold: tuple[bool, bool] = (False, False)
  back: float = 2.7  # m from the comma to the camera


@dataclass
class Status:
  camera: str = "looking"  # looking, opening, running, small, gone, ended
  camera_name: str = ""
  detector: str = "starting"
  took: float = 0.0  # s a look takes
  resting: bool = False
  link: State = field(default_factory=State)
  aimed: float = 0.0  # how far the calibration is, 0 to 1
  recording: str = ""
  recorded: int = 0
  trouble: str = ""


class Engine:
  def __init__(self, saved: Saved, *, video: Path | None = None, hurry: bool = False, link: Callable | None = None, detector: Callable | None = None,
               faces: Callable | None = None, connect: bool | None = None):
    """A recording in place of the camera never gets to the comma, unless ``connect`` says so: it would show cars that are not there."""
    self.saved, self._video, self._hurry = saved, video, hurry
    connect = video is None if connect is None else connect
    self._make_link = link or (lambda heard: Link(heard, code=saved.code, address=saved.address) if connect else None)
    self._make_detector, self._make_faces = detector or detectors.Yolo, faces
    self.status, self.view = Status(), View()
    self.motion = Motion()
    self.patience = detectors.Patience()
    self._lanes: deque[tuple[list, list]] = deque(maxlen=4)
    self._hold = (False, False)
    self._over = threading.Event()
    self._detector = None
    self._new = self._new_aim = self._new_camera = False
    self._recorder: Recorder | None = None
    self._lock = threading.Lock()
    self.raw: np.ndarray | None = None  # the camera's own picture, for the lens check
    self._calibrator: Calibrator | None = None
    self._to_calibrate: tuple | None = None
    self._calibrate = threading.Condition()
    self.link = None
    self._looking: Looking | None = None
    self._threads = [threading.Thread(target=work, daemon=True, name=name) for work, name in
                     ((self._load, "detector"), (self._run, "pictures"), (self._calibration, "calibration"))]

  def start(self) -> Engine:
    self.link = self._make_link(self._heard)
    for thread in self._threads:
      thread.start()
    return self

  # What people change

  def change(self, what: Callable[[Saved], None]) -> None:
    """Lets ``what`` change something about the lens or the mount, while nothing else does."""
    with self._lock:
      what(self.saved)
      self._calibrator, self._new = None, True
    self.saved.write()

  def camera_changed(self) -> None:
    self._new_camera = True

  def code_changed(self) -> None:
    if self.link is not None:
      self.link.code, self.link.address = self.saved.code, self.saved.address

  def record(self, on: bool) -> None:
    with self._lock:
      recorder, self._recorder = self._recorder, Recorder(recordings(), self.view.rate or 30.0) if on else None
    if recorder is not None:
      recorder.close()

  # The comma

  def _heard(self, message: dict, now: float) -> None:
    try:
      self.motion.add(now - CAR_LATE, float(message["v"]), float(message.get("w", 0.0)))
      if "lanes" in message and "edges" in message:
        self._lanes.append((message["lanes"], message["edges"]))
      hold = message.get("hold")
      self._hold = (bool(hold[0]), bool(hold[1])) if isinstance(hold, list) and len(hold) == 2 else (False, False)
      self.patience.model(message)
    except (KeyError, TypeError, ValueError):
      return
    recorder = self._recorder
    if recorder is not None:
      recorder.car(message, now)

  # Threads

  def _load(self) -> None:
    detectors.last_in_line()
    try:
      self._detector = self._make_detector()
      self.status.detector, self.status.took = self._detector.name, getattr(self._detector, "took", 0.0)
      self.status.trouble = getattr(self._detector, "trouble", "") or self.status.trouble
    except Exception as error:
      self.status.detector = "off"
      self.status.trouble = f"The detector does not start: {error}"[:300]

  def _calibration(self) -> None:
    """Beside everything else: it may take longer than there is time between two pictures."""
    unsaved, wrote = False, -1e9
    while not self._over.is_set():
      with self._calibrate:
        self._calibrate.wait_for(lambda: self._to_calibrate is not None or self._over.is_set(), 1.0)
        job, self._to_calibrate = self._to_calibrate, None
      if job is None:
        continue
      calibrator, *picture = job
      try:
        mount = calibrator.see(*picture)
      except Exception as error:  # the next pictures are others
        self.status.trouble = f"Calibration: {type(error).__name__}: {error}"[:300]
        continue
      self.status.aimed = calibrator.found.part
      with self._lock:
        if mount is not None and calibrator is self._calibrator:
          self.saved.mount, self.saved.aimed, self._new_aim, unsaved = mount, True, True, True
      if unsaved and time.monotonic() - wrote > SAVE_EVERY:
        self.saved.write()
        unsaved, wrote = False, time.monotonic()

  def _open(self):
    if self._video is not None:
      return Recording(self._video, hurry=self._hurry)
    known = likely(cameras(), self.saved.camera)
    return Live(known) if known is not None else None

  def _run(self) -> None:
    source, began = None, 0.0
    try:
      while not self._over.is_set():
        if source is None or self._new_camera:
          if source is not None:
            source.close()
          self._new_camera = False
          source = self._open()
          if source is None:
            self.status.camera = "looking"
            self._over.wait(1.0)
            continue
          self.status.camera_name = source.name
          self._begin()
        found = source.newest()
        self.status.camera = source.state
        if found is None:
          if time.monotonic() - began > LONGEST:
            self.view = View()
          continue
        began = time.monotonic()
        try:
          self._picture(*found, source)
        except Exception as error:
          self.status.trouble = f"{type(error).__name__}: {error}"[:300]
          traceback.print_exc()
          self._begin()
    finally:
      if source is not None:
        source.close()

  def _begin(self) -> None:
    """Nothing is known any more."""
    saved = self.saved
    self._new = self._new_aim = False
    self._redraw = Redraw(saved.lens)
    self._camera = camera(saved.lens, saved.mount)
    self._half = saved.lens.sides - SPARE
    faces = None
    if self._make_faces is not None:
      faces = self._make_faces()
    else:
      try:
        from openpilot.starpilot.pine.sense.faces import Faces
        faces = Faces()
      except Exception as error:
        self.status.trouble = f"Directions of cars are guessed: {error}"[:300]
    self._eyes = RearEyes(None, saved.mount.back, saved.mount.left, faces)
    with self._lock:
      self._calibrator = Calibrator(saved.lens, saved.mount, height_known=saved.height_known, aimed=saved.aimed)
    self._last: float | None = None
    self._looking: Looking | None = None
    self._count = 0
    self._rate = 0.0

  def _picture(self, raw: np.ndarray, taken: float, source) -> None:
    source_raw = raw
    if (flip := self.saved.flip) is not None:
      raw = cv2.flip(raw, flip)
    self.raw = raw
    recorder = self._recorder
    if recorder is not None:
      recorder.picture(source_raw, taken)
      self.status.recording, self.status.recorded = recorder.path.name, recorder.pictures
      self.status.trouble = recorder.trouble or self.status.trouble
    else:
      self.status.recording = ""
    if self._new:
      self._begin()
    if self._new_aim:
      self._new_aim = False
      self._camera = camera(self.saved.lens, self.saved.mount)
      self._eyes.set_out(self.saved.mount.back, self.saved.mount.left)
      self._eyes._level = Level()  # what was learned about the horizon was this camera's old aim
    if isinstance(source, Recording):
      for at, message in source.said(taken + 0.05):
        self._heard(message, at)
    past = taken - self._last if self._last is not None else 0.0
    if past < 0 or past > LONGEST:
      self._begin()
      past = 0.0
    eyes, picture = self._eyes, Picture(*self._redraw(raw), self._camera)
    speed, turn = self.motion.between(taken - past, taken)
    if past:
      eyes.drive(speed, turn, past)
      self._rate += (1 / past - self._rate) * 0.05 if self._rate else 1 / past
    self._last = taken
    self._count += 1
    while self._lanes:
      eyes.told(*self._lanes.popleft())
    self._look(eyes, picture)
    if self._count % ROAD_EVERY == 0:
      eyes.look_at_road(picture, past * ROAD_EVERY)
    seen = eyes.seen(self._half)
    if self.link is not None:
      self.link.tell({**seen, "taken": taken})
    boxes = [(*one.box, number) for number, one in eyes.flows["narrow"].boxes.items()]
    with self._calibrate:
      if self._to_calibrate is None and abs(speed) > 2.0 and self._calibrator is not None:
        self._to_calibrate = self._calibrator, picture.y, taken, speed, turn, [box[:4] for box in boxes]
        self._calibrate.notify()
    self.status.link = self.link.state if self.link is not None else State("apart")
    self.status.resting = self.patience.resting
    self.view = View(picture.y, picture.uv, self._camera, boxes, seen["cars"], self._lines(eyes), speed, self._rate, self._hold, self.saved.mount.back)

  def _look(self, eyes: RearEyes, picture: Picture) -> None:
    looking = self._looking
    if looking is not None and looking.done:
      self._looking = None
      if looking.error is not None:
        eyes.give_up()
        self.status.trouble = f"The detector stumbled: {looking.error}"[:300]
      else:
        self.patience.look(looking.took)
        self.status.took += (looking.took - self.status.took) * 0.1
        eyes.finish(*looking.answer, picture)
    else:
      eyes.follow(picture, "narrow", None)
    wait = self.patience.wait()
    if self._looking is None and self._detector is not None and wait is not None and wait <= 0:
      eyes.detector = self._detector
      self._looking = Looking(self._detector, eyes.begin(picture), "narrow")

  def _lines(self, eyes: RearEyes) -> list:
    """Where the lane lines are in the picture."""
    from openpilot.starpilot.pine.rear.road_behind import MODEL_X
    if eyes._model is None:
      return []
    lines, sure, there = eyes._model[0], eyes._model[1], np.linspace(3.0, 60.0, 30)
    result = []
    known = {(number, round(offset, 1)): style for number, offset, style, _, _ in eyes.paint.result()}
    for number in range(4):
      if sure[number] > 0.3:
        known.setdefault((number, 0.0), None)
    for (number, offset), style in known.items():
      u, v, ahead = self._camera.project(there, np.interp(there, MODEL_X, lines[number]) + offset)
      good = ahead > 0.5
      result.append((np.stack((u[good], v[good]), axis=1), style))
    return result

  def close(self) -> None:
    self._over.set()
    with self._calibrate:
      self._calibrate.notify_all()
    for thread in self._threads[1:]:
      if thread.is_alive():
        thread.join(4.0)
    if (looking := self._looking) is not None:  # its thread must not be in the middle of the network when the program ends
      until = time.monotonic() + 2.0
      while not looking.done and time.monotonic() < until:
        time.sleep(0.02)
    self.record(False)
    self.saved.write()
    if self.link is not None:
      self.link.close()
