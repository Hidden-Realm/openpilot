"""A whole drive without a car: the calculated road (scene.py) goes through this program and the comma's own, over a real connection.

What the camera would take is calculated first and then played at the speed it would have on the road. In between are the real programs: the
engine with its following, lane lines and calibration, the connection, the comma's receiver, and the tracker of the 3D view. Only the
detector is replaced, as calculated cars are none to a network that learned from real ones.
"""

from __future__ import annotations

from pathlib import Path
import threading
import time

import cv2
import numpy as np

from openpilot.starpilot.pine.rear import receiver
from openpilot.starpilot.pine.sense.tracks import Tracker
from pine_rear.engine import Engine
from pine_rear.link import Link, WifiLine
from pine_rear.saved import Saved
from scene import LANE, KnowsAll, Other, Road, Scene

CODE = "ABCDEFGH"


def lanes(scene: Scene, time_: float) -> dict:
  """What the driving model would see of the lines just ahead of the comma."""
  ours = scene.ours(time_)
  def aside(lane: float) -> float:
    return round(scene.road.seen_from(ours, ours + 6.75, lane * LANE)[1], 2)
  return {"lanes": [[aside(lane), 0.95] for lane in (1.5, 0.5, -0.5, -1.5)], "edges": [[aside(1.6), 0.3], [aside(-2.6), 0.3]]}


class Film:
  """The pictures, calculated ahead and kept small."""
  name, state, rate = "calculated", "running", 15.0

  def __init__(self, scene: Scene, seconds: float, rate: float = 15.0):
    self.scene, self.rate = scene, rate
    self.times = [number / rate for number in range(int(seconds * rate))]
    self.pictures = [cv2.imencode(".jpg", scene.picture(at), (cv2.IMWRITE_JPEG_QUALITY, 92))[1] for at in self.times]


class Source:
  """Plays a film as the camera would."""
  name, state = "calculated", "running"

  def __init__(self, film: Film, began: float, knows: KnowsAll):
    self.film, self.began, self.knows, self.number = film, began, knows, 0
    self.shown: dict[float, int] = {}

  def newest(self, wait: float = 0.5):
    if self.number >= len(self.film.times):
      self.state = "ended"
      time.sleep(0.05)
      return None
    now = time.monotonic() - self.began
    late = [number for number, at in enumerate(self.film.times) if at <= now]
    if late and late[-1] > self.number:
      self.number = late[-1]  # as a camera: only the newest
    at = self.film.times[self.number]
    if (left := self.began + at - time.monotonic()) > 0:
      time.sleep(left)
    picture = cv2.imdecode(self.film.pictures[self.number], cv2.IMREAD_COLOR)
    self.number += 1
    self.knows.time = at
    return picture, self.began + at

  def close(self) -> None:
    pass


class Car:
  """The messages on the comma."""

  def __init__(self, scene: Scene, began: float):
    self.scene, self.began, self.count = scene, began, 0

  def read(self) -> dict:
    at = time.monotonic() - self.began
    self.count += 1
    said = {"v": self.scene.speed, "w": round(self.scene.turn(at), 4), "on": True, "ms": 20.0, "drop": 0.0, "big": False}
    return {**said, **lanes(self.scene, at)} if self.count % 4 == 0 else said


class Drive:
  """``run`` plays the film and calls ``each(time, report, tracker)`` twenty times a second with what the comma's 3D view has then."""

  def __init__(self, film: Film, folder: Path, *, saved: Saved | None = None, before: float = 1.0):
    self.film, scene = film, film.scene
    self.began = time.monotonic() + before
    self.knows = KnowsAll(scene)
    self.source = Source(film, self.began, self.knows)
    self.log: list[str] = []
    self.receiver = receiver.Receiver(port=0, bind="127.0.0.1", code=lambda: CODE, car=lambda: Car(scene, self.began), seen=str(folder / "seen"),
                                      status=str(folder / "status"), beside=str(folder / "beside"), log=self.log.append)
    self._over = False
    threading.Thread(target=self._comma, daemon=True).start()
    self.seen = str(folder / "seen")
    self.beside = str(folder / "beside")
    saved = saved or Saved(lens=scene.lens, mount=scene.mount, aimed=True, place=folder / "settings.json")

    def link(heard):
      made = Link(heard, code=CODE, cable=lambda: None, wifi=False)
      made._cable = lambda: WifiLine("127.0.0.1", self.receiver.port)
      return made
    self.engine = Engine(saved, link=link, detector=lambda: self.knows, faces=lambda: None)
    self.engine._open = lambda: self.source

  def _comma(self) -> None:
    while not self._over:
      self.receiver.step()

  def run(self, each) -> None:
    self.engine.start()
    tracker, told, last = Tracker(), 0.0, time.monotonic()
    try:
      while (at := time.monotonic() - self.began) < self.film.times[-1]:
        now = time.monotonic()
        turn = self.film.scene.turn(at)
        tracker.move(self.film.scene.speed, turn, now - last)
        last = now
        tracker.lane = 0.0, turn / self.film.scene.speed, tracker.clock  # as the driving model would tell it
        report = receiver.behind(now, told, self.seen)
        if report is not None:
          told = report["told"]
          tracker.from_behind(report["cars"], report["sees"], now - report["at"], turn)
        if at > 0:
          each(at, report, tracker)
        time.sleep(max(0.05 - (time.monotonic() - now), 0.0))
    finally:
      self._over = True
      self.engine.close()


def busy_road(seconds: float, *, curved: bool = True, seed: int = 3) -> Film:
  """A car behind us, one that comes up on the left and passes, a slower one that we have passed on the right, and one farther back."""
  def bend(s: float) -> float:
    return 0.0035 * min(max((s - 90) / 60, 0.0), 1.0) if curved else 0.0
  others = [Other(-17, 0, 26.2), Other(-38, 1, 31.5), Other(8, -1, 21.0), Other(-62, 0, 26.0)]
  return Film(Scene(Road(bend), others, speed=26.0, seed=seed, coarse=True), seconds)


__all__ = ["Drive", "Film", "busy_road", "lanes", "np"]
