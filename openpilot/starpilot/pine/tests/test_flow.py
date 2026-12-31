"""What the detector found stays known between its looks, also when only a part of it is left in the picture."""
import math
import time

import cv2
import numpy as np
import pytest

from openpilot.starpilot.pine.sense import flow as flows
from openpilot.starpilot.pine.sense.detector import Found, Looked
from openpilot.starpilot.pine.sense.flow import Carried, Flow, moved
from openpilot.starpilot.pine.sense.tracks import Sighting, Tracker
from openpilot.starpilot.pine.sense.view_from import Camera
from openpilot.starpilot.pine.sense.worker import Eyes, Looking

WIDE, TALL = 1344, 760


def noise(seed, wide, tall, grain):
  few = np.random.default_rng(seed).integers(20, 235, (tall // grain + 2, wide // grain + 2)).astype(np.uint8)
  return cv2.resize(few, (wide, tall), interpolation=cv2.INTER_CUBIC)


GROUND, CAR = noise(1, WIDE, TALL, 9), noise(2, 200, 130, 14)


def picture(box):
  """The road with something on it that fills a box."""
  left, top, right, bottom = (round(value) for value in box)
  y, thing = GROUND.copy(), cv2.resize(CAR, (right - left, bottom - top), interpolation=cv2.INTER_AREA)
  a, b, c, d = max(left, 0), min(right, WIDE), max(top, 0), min(bottom, TALL)
  if a < b and c < d:
    y[c:d, a:b] = thing[c - top:d - top, a - left:b - left]
  return y


def close(one, other, off):
  return one is not None and max(abs(a - b) for a, b in zip(one, other, strict=True)) < off


@pytest.mark.parametrize("before, after", [((600, 330, 700, 400), (606, 331, 706, 401)),  # it moves
                                           ((500, 300, 620, 380), (492, 298, 626, 387)),  # it comes nearer
                                           ((400, 200, 900, 560), (380, 190, 900, 565)),  # it is large
                                           ((700, 370, 726, 388), (703, 370, 729, 388))])  # and small
def test_a_box_goes_where_its_picture_goes(before, after):
  assert close(moved(picture(before), picture(after), before), after, 3 + 0.03 * (after[2] - after[0]))


def test_what_is_gone_is_not_found_elsewhere():
  box = 600, 330, 700, 400
  assert moved(picture(box), noise(5, WIDE, TALL, 9), box) is None
  assert moved(picture(box), np.full_like(GROUND, 90), box) is None


def test_it_is_followed_until_little_of_it_is_left():
  """The next lane's car while we pass it: its back leaves the picture first, and then all of it."""
  flow, box = Flow(), (1000.0, 250.0, 1240.0, 480.0)
  flow.see(picture(box), 0.0)
  flow.boxes[7] = Carried(box, "car", 0.0)
  followed = []
  for step in range(1, 14):
    box = box[0] + 22, box[1], box[2] + 22, box[3]
    flow.see(picture(box), step * .1)
    if 7 not in flow.boxes:
      break
    assert close(flow.boxes[7].box, box, 12)  # all of it, also where the picture ends
    followed.append((WIDE - box[0]) / (box[2] - box[0]))
  assert min(followed) < 0.6
  assert 7 not in flow.boxes or min(followed) > flows.LEFT


def test_it_is_forgotten_when_the_detector_does_not_find_it_again():
  flow, box = Flow(), (600.0, 330.0, 700.0, 400.0)
  flow.see(picture(box), 0.0)
  flow.boxes[1] = Carried(box, "car", 0.0)
  for step in range(1, 40):
    flow.see(picture(box), step * .1)
  assert not flow.boxes


def test_an_answer_that_comes_late_is_brought_to_now():
  flow, box = Flow(), (500.0, 330.0, 600.0, 400.0)
  flow.begin(picture(box), 0.0)
  still, gone = Found("car", .8, *box), Found("light", .8, 900.0, 100.0, 908.0, 120.0)  # one too small to be followed
  for step in range(1, 6):
    flow.see(picture((box[0] + 8 * step, box[1], box[2] + 8 * step, box[3])), step * .1)
  brought, lost = flow.bring([still, gone])
  assert lost == [gone] and len(brought) == 1 and brought[0].kind == "car"
  assert close((brought[0].left, brought[0].top, brought[0].right, brought[0].bottom), (540, 330, 640, 400), 4)


def test_both_cameras_agree_where_something_is():
  narrow = Camera.mounted(WIDE, TALL, 1140.0, (0.0, 0.01, 0.02), 1.22)
  wide = Camera.mounted(WIDE, TALL, 425.0, (0.0, 0.01, 0.02), 1.22, (0.0, 0.01, -0.01), fisheye=True)

  def outline(camera, x, y):
    u, v, _ = camera.project(np.array((x, x)), np.array((y + 1, y - 1)), np.array((1.5, 0.0)))
    return float(u[0]), float(v[0]), float(u[1]), float(v[1])
  assert close(wide.shown(narrow, outline(narrow, 14.0, 3.0)), outline(wide, 14.0, 3.0), 2.5)


def seen(x, y=3.6, sure=.8, **more):
  return Sighting("car", sure, x, y, 0., .05 * x + .3, .2, way=(0., 1), **more)


def test_followed_from_one_look_its_speed_is_known_before_the_next():
  tracker, x = Tracker(), 40.0
  tracker.move(25., 0., .05)
  tracker.update([seen(x)], lambda x, y: True, .6)
  number = tracker.tracks[0].id
  for _ in range(8):  # 0.8 s, with one look of the detector the whole time
    tracker.move(25., 0., .1)
    x -= .8  # it drives 17 m/s
    tracker.follow([seen(x, track=number), seen(80., track=999)])
  thing, = tracker.result()
  assert abs(thing["x"] - x) < 1.5 and thing["moving"] and abs(thing["vx"] - 17.) < 4


def test_what_the_detector_never_finds_again_is_not_drawn_for_being_followed():
  tracker = Tracker()
  tracker.update([seen(30.)], lambda x, y: True, .6)
  number = tracker.tracks[0].id
  drawn = []
  for _ in range(10):
    tracker.move(0., 0., .3)
    tracker.follow([seen(30., track=number)])
    tracker.move(0., 0., .3)
    tracker.update([], lambda x, y: True, .6, followed={number: (0., 0., 1., 1.)})
    drawn.append(bool(tracker.result()))
  assert not any(drawn[3:]) and not tracker.tracks


@pytest.mark.parametrize("windows", [True, False])
def test_a_car_next_to_us_stays_when_only_its_flank_is_left(windows):
  """At nearly our speed for ten seconds: the detector knows no doors, and they are all there is to see."""
  camera = Camera.mounted(WIDE, TALL, 425.0, (0., 0., 0.), 1.22, fisheye=True)
  from openpilot.starpilot.pine.sense.tracks import Window
  tracker, x, there = Tracker(), 9.0, []
  for step in range(200):
    x -= .05 * 1.0
    tracker.move(27., 0., .05)
    if step % 13 == 0:
      tracker.update([seen(x)] if x > 5 else [], lambda x, y: x > 4, .65, Window(camera, 0, TALL, 0., 2.1))
    if windows and step % 4 == 0:
      tracker.through_windows([[x, False] if -5 < x < 1.5 else None, None])
    if step > 60:
      there.append([thing for thing in tracker.result() if abs(thing["x"] - x) < (2.5 if windows else 5.) and abs(thing["y"] - 3.6) < 1])
  assert np.mean([bool(things) for things in there]) > (.97 if windows else .8)
  assert len({thing["id"] for things in there for thing in things}) == 1


def test_a_parked_car_we_drive_past_is_not_taken_along():
  tracker, x = Tracker(), 30.0
  for step in range(60):
    x -= 10 * .05
    tracker.move(10., 0., .05)
    if x > 5 and step % 10 == 0:
      tracker.update([Sighting("car", .8, x, 4.5, 0., .05 * x + .3, .2)], lambda x, y: x > 4, .5)
  for _ in range(40):
    tracker.move(10., 0., .05)
  assert not [thing for thing in tracker.result() if thing["x"] > -8]


class Slow:
  def __init__(self, found=(), error=None):
    self.found, self.error = list(found), error

  def prepare(self, y, uv, far, twice=False):
    return y.shape

  def answer(self, job):
    time.sleep(.05)
    if self.error:
      raise self.error
    return self.found, Looked((0, job[0]), 2.1)


def test_a_look_in_a_thread_gives_its_answer_or_its_error():
  good, bad = Looking(Slow([1]), (TALL, WIDE), "wide"), Looking(Slow(error=RuntimeError("no")), (TALL, WIDE), "narrow")
  assert not good.done and not bad.done
  end = time.monotonic() + 5
  while not (good.done and bad.done) and time.monotonic() < end:
    time.sleep(.01)
  assert good.answer[0] == [1] and good.error is None and good.took > .04 and isinstance(bad.error, RuntimeError)


def test_eyes_follow_through_a_slow_look():
  """A car ahead comes nearer while the detector works; what is told is where it is when the answer is there."""
  camera = Camera.mounted(WIDE, TALL, 1140.0, (0., 0., 0.), 1.22)
  from openpilot.starpilot.pine.sense.paint import Picture
  colors = np.full((TALL // 2, WIDE // 2, 2), 128, np.uint8)

  def outline(x):
    u, v, _ = camera.project(np.array((x - 2.3, x - 2.3)), np.array((.92, -.92)), np.array((1.5, 0.)))
    return float(u[0]), float(v[0]), float(u[1]), float(v[1])
  detector, x = Slow(), 30.0
  eyes = Eyes(detector)
  told = []
  for step in range(40):
    x -= .05 * 6
    eyes.move(20., 0., .05)
    now = Picture(picture(outline(x)), colors, camera)
    if step % 13 == 0:
      detector.found = [Found("car", .85, *outline(x))]
      job = eyes.begin(now)
    elif step % 13 == 9:
      eyes.finish(*detector.answer(job), now, None)
    elif step % 4 == 0:
      eyes.follow(now, "narrow", None)
    if step > 24:
      told += [abs(thing["x"] - x) for thing in eyes.report()["things"]]
  assert len(told) >= 14 and max(told) < 3.5 and math.isfinite(sum(told))
