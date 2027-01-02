"""The whole way: pictures, this program, a real connection, the comma's program, and who the 3D view then knows of."""

import math
from pathlib import Path
import sys

import numpy as np
import pytest

from drive import Drive, busy_road
from openpilot.starpilot.pine.beside import _read
from openpilot.starpilot.pine.sense.paint import LEFT_DASHED, RIGHT_DASHED, YELLOW


@pytest.mark.parametrize("curved", [False, True])
def test_everybody_behind_is_where_they_are(tmp_path: Path, curved: bool):
  film = busy_road(8.6, curved=curved)
  errors: dict[int, list] = {}
  names: dict[int, set] = {}
  holds: list[tuple[float, bool, bool]] = []
  styles: dict[int, list] = {}

  def each(at: float, report: dict | None, tracker) -> None:
    truth = film.scene.truth(at)
    for car in tracker.result():
      near = min(truth, key=lambda one: math.hypot(one[2] - car["x"], one[3] - car["y"]))
      errors.setdefault(near[0], []).append((at, near[2], car["x"] - near[2], car["y"] - near[3]))
      names.setdefault(near[0], set()).add(car["id"])
    one = next(other for other in truth if other[0] == 1)
    holds.append((one[2], *_read(drive.beside)))
    if report is not None and at > 5:
      for number, offset, style, *_ in report["lines"]:
        if style is not None and abs(offset) < 0.3:
          styles.setdefault(number, []).append(style)

  drive = Drive(film, tmp_path)
  drive.run(each)
  assert drive.receiver.reports > 60, drive.engine.status
  for number, most in ((0, 0.6), (1, 1.2), (2, 1.2)):  # the car behind us, the one that overtakes, and the one we have passed
    found = np.array([row for row in errors[number] if row[0] > 2.0 and -35 < row[1] < 6])
    assert len(found) > 60
    assert np.percentile(np.abs(found[:, 2]), 90) < most, f"car {number} along the road"
    assert np.percentile(np.abs(found[:, 3]), 90) < 1.1, f"car {number} to the side"
  # It keeps its identity from far behind until it has passed
  assert len(names[1]) == 1
  # An automatic lane change to the left waits while it comes up and while it is beside us, and it never waits because of the lane alone
  near = [left for x, left, _ in holds if -22 < x < 2]
  # On the comma a file that is being replaced can be read all the same; on Windows a look at it fails now and then
  assert sum(near) >= len(near) * (0.8 if sys.platform == "win32" else 1.0)
  assert not any(left for x, left, _ in holds if x < -50)
  # And the paint: yellow and solid on our left, dashed white lines on both sides of us
  usual = {number: max(set(every), key=every.count) for number, every in styles.items() if len(every) > 10}
  assert usual.get(0, YELLOW) == YELLOW
  assert usual[1] == usual[2] == LEFT_DASHED | RIGHT_DASHED


def test_nothing_is_sent_twice_or_after_the_camera_is_gone(tmp_path: Path):
  film = busy_road(2.0)
  drive = Drive(film, tmp_path)
  drive.run(lambda *_: None)
  assert 15 < drive.receiver.reports <= len(film.times)
