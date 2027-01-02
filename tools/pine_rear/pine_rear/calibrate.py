"""Finds out while driving how the rear camera is mounted, from how the picture moves.

Two things are looked for, both on straight stretches and with what other cars hide left out:

* Where the car comes from. Everything that stands still runs toward one point in the picture, and that point is straight back. So
  the camera's aim, up and down and to the sides, is known to a small part of a degree after a minute of driving.
* How high it is. The road a few meters behind the car runs away with the speed the comma tells; how fast that looks depends on
  the camera's height alone. A camera that is turned sideways sees one side of the road run faster than the other.

Each look is rough, and a bump or a passing truck spoils some. What counts is the middle of hundreds of them, and that is kept
between drives, so that it only has to be found once. Moving the camera shows: the new looks then agree with each other and not with
the old ones.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import cv2
import numpy as np

from openpilot.starpilot.pine.sense.view_from import _ANGLES, _RADII, Camera
from pine_rear.lens import Lens, Mount, camera

SLOWEST, FASTEST = 5.0, 45.0  # m/s at which it looks for the aim
ROAD_SPEED = 3.0, 20.0  # m/s at which it looks at the road: faster, it is a blur
STRAIGHT = 0.05  # radians/s of turning at most
POINTS = 320
MOVED = 0.0018  # radians a point must have moved for its way to say anything
ROUGHLY, EXACTLY = 0.004, 0.0005  # radians a point may be seen beside where it should be, at first and in the end
NODS, WAVERS = 0.05, 0.02  # radians/s the camera usually nods and rolls with the car, and turns otherwise than the comma says
ENOUGH = 40  # points that agree
KEEP = 400  # looks
SURE = 30  # looks after which a result is used
APART = 0.06, 0.2  # s between the two pictures of a look
UNHURRIED = 8.0  # m/s, faster than which a third of that is enough
AGAIN = 0.25  # s between two looks
FAR_OFF = math.radians(1.2)  # the newest looks this far from the rest: the camera was moved
NEWEST = 24
RETRY = math.radians(0.15)  # a correction of the aim this large makes what was found about the height worthless
DOUBT = 0.06  # how far apart, as a part of it, the looks at the height may be
NEAR, FAR, ASIDE = 2.6, 9.0, 2.2  # m behind the camera, and to the sides, where the road is looked at
LK = {"winSize": (21, 21), "maxLevel": 3, "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02)}


def rays(view: Camera, points: np.ndarray) -> np.ndarray:
  """Directions (n, 3) to the right, down and forward of points in the redrawn picture."""
  across = (points - (view.width / 2, view.height / 2)) / view.focal
  out = np.maximum(np.hypot(across[:, 0], across[:, 1]), 1e-9)
  angle = np.interp(out, _RADII, _ANGLES)
  return np.concatenate((across / out[:, None] * np.sin(angle)[:, None], np.cos(angle)[:, None]), axis=1)


def turned_about(axis: np.ndarray, angle: float) -> np.ndarray:
  """The matrix that turns directions about an axis."""
  return cv2.Rodrigues(np.asarray(axis, np.float64) * angle)[0]


def way_back(before: np.ndarray, after: np.ndarray, past: float, start: np.ndarray) -> tuple[np.ndarray, np.ndarray, int] | None:
  """Straight back, as a direction in the picture's axes, from where standing things were seen and are seen now ``past`` seconds later. With it
  how the camera itself turned in between (radians, over a bump mostly), and how many points agree. ``start`` is the best guess so far.

  A point, the way back and where the point is seen a moment later lie in one plane, unless the camera turned. Both are found together: points
  far away show the turning, near ones and those at the sides the way."""
  if (np.linalg.norm(np.cross(before, after), axis=1) > MOVED).sum() < ENOUGH:
    return None
  back, spin = start / np.linalg.norm(start), np.zeros(3)
  usual = np.diag(1 / (np.array((NODS, WAVERS, NODS)) * past) ** 2)  # right, down and forward: nodding, turning, rolling
  weight = np.ones(len(before))
  rough = ROUGHLY
  for step in range(18):
    side = np.cross(back, (1.0, 0.0, 0.0) if abs(back[0]) < 0.7 else (0.0, 1.0, 0.0))
    side /= np.linalg.norm(side)
    other = np.cross(back, side)
    moved = before + np.cross(spin, before)
    normals = np.cross(moved, after)
    reach = np.maximum(np.linalg.norm(np.cross(before, back), axis=1), 0.02)
    off = normals @ back / reach  # radians beside its plane
    # How that changes with the turning (three) and with the way (two)
    turns = np.stack([np.cross(np.cross(axis, before), after) @ back for axis in np.eye(3)], axis=1)
    slopes = np.concatenate((turns, (normals @ side)[:, None], (normals @ other)[:, None]), axis=1) / reach[:, None]
    weight = 1 / np.maximum(np.abs(off) / rough, 1.0) * (np.abs(off) < 6 * rough)
    if (weight > 0).sum() < ENOUGH:
      return None
    scale = (slopes * weight[:, None]).T @ slopes / rough ** 2
    scale[:3, :3] += usual
    push = -(slopes * weight[:, None]).T @ off / rough ** 2
    push[:3] -= usual @ spin
    change = np.linalg.solve(scale + np.diag((0, 0, 0, 1.0, 1.0)), push)
    spin = spin + change[:3]
    back = back + side * change[3] + other * change[4]
    back /= np.linalg.norm(back)
    rough = max(rough * 0.75, EXACTLY)
    if step > 8 and np.abs(change).max() < 1e-6:
      break
  agree = np.abs(off) < 3 * EXACTLY
  moves = (after - before - np.cross(spin, before)) @ back
  longer = np.linalg.norm(np.cross(before + np.cross(spin, before), after), axis=1) > MOVED
  if (agree & longer).sum() < ENOUGH or agree.mean() < 0.55 or (moves[agree & longer] > 0).mean() < 0.9:
    return None
  return back, spin, int(agree.sum())


def aim(back: np.ndarray) -> tuple[float, float]:
  """Pitch and yaw of a camera that has straight back in that direction."""
  return -math.asin(min(max(float(back[1]), -1.0), 1.0)), math.atan2(float(back[0]), float(back[2]))


def road_under(before: np.ndarray, after: np.ndarray, gone: float) -> tuple[float, float] | None:
  """How high the camera is and how far it leans, from points on the road in the camera's view (ahead, left, up) before and after the car went
  ``gone`` meters. Each is a direction."""
  a1, b1 = before[:, 0] / -before[:, 2], before[:, 1] / -before[:, 2]
  a2, b2 = after[:, 0] / -after[:, 2], after[:, 1] / -after[:, 2]
  # a is how far ahead something is in camera heights, and b how far to the side. Leaning by d makes a (1 + d b) of a.
  left = np.stack((np.full(len(a1), gone), -(a2 * b2 - a1 * b1)), axis=1)
  right = a2 - a1
  rough = 1 + a1 ** 2 + a2 ** 2  # the same error in the picture is more meters farther away
  weight = 1 / rough
  result = np.zeros(2)
  for _ in range(8):
    scale = (left * weight[:, None]).T @ left
    if abs(np.linalg.det(scale)) < 1e-12:
      return None
    result = np.linalg.solve(scale, (left * weight[:, None]).T @ right)
    off = np.abs(left @ result - right) / rough
    middle = max(float(np.median(off)), 1e-4)
    weight = 1 / rough / np.maximum(off / (1.5 * middle), 1.0) * (off < 6 * middle)
  if result[0] <= 0.05 or (weight > 0).sum() < 0.5 * len(weight):
    return None
  # Both must have gone straight back, or they were no points of the road.
  drift = np.abs((b2 - b1) / result[0])[weight > 0]
  return (1 / float(result[0]), float(result[1])) if float(np.median(drift)) < 0.12 * max(gone, 0.3) + 0.02 else None


@dataclass
class Found:
  """What is known so far, for the screen and the settings file."""
  aims: int = 0
  heights: int = 0
  moved: bool = False  # the camera was moved since the last time

  @property
  def part(self) -> float:
    return min(self.aims / SURE, 1.0)


class Calibrator:
  def __init__(self, lens: Lens, mount: Mount, *, height_known: bool = False, aimed: bool = False):
    """``height_known`` when somebody measured it, so that it is left alone, and ``aimed`` when the mount was found in an earlier drive."""
    self.lens, self.mount, self.height_known = lens, mount, height_known
    self.view = camera(lens, mount)
    self.found = Found(aims=SURE if aimed else 0)
    self._aims: deque[tuple[float, float]] = deque(maxlen=KEEP)
    self._roads: deque[tuple[float, float]] = deque(maxlen=KEEP)
    if aimed:
      self._aims.extend([(mount.pitch, mount.yaw)] * SURE)
      self._roads.extend([(mount.up, mount.roll)] * SURE)
    self._held: tuple[float, np.ndarray, np.ndarray] | None = None
    self._last = -1e9

  def see(self, y: np.ndarray, time: float, speed: float, turn: float, boxes=()) -> Mount | None:
    """A picture as ``Redraw`` made it, and how the car moves. Returns a mount when that is better known than before."""
    if not SLOWEST * 0.6 < speed < FASTEST or abs(turn) > STRAIGHT:
      self._held = None
      return None
    if self._held is not None and time - self._held[0] > APART[1]:
      self._held = None
    if self._held is None:
      if time - self._last >= AGAIN:
        self._held = time, y.copy(), self._small(y)
      return None
    began, whole, small = self._held
    past = time - began
    if past < (APART[0] if speed < UNHURRIED else APART[0] / 3):
      return None
    self._held, self._last = None, time
    changed = self._look_back(small, self._small(y), boxes, turn * past, past) if speed > SLOWEST else False
    if ROAD_SPEED[0] < speed < ROAD_SPEED[1] and self.found.aims >= SURE:
      changed = self._look_down(whole, y, speed * past, turn * past, boxes) or changed
    return self._settle() if changed else None

  @staticmethod
  def _small(y: np.ndarray) -> np.ndarray:
    return cv2.resize(y, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)

  def _look_back(self, before: np.ndarray, after: np.ndarray, boxes, turned: float, past: float) -> bool:
    mask = np.full(before.shape, 255, np.uint8)
    for left, top, right, bottom in boxes:
      pad = 0.15 * (right - left) + 6
      cv2.rectangle(mask, (int((left - pad) / 2), int((top - pad) / 2)), (int((right + pad) / 2), int((bottom + pad) / 2)), 0, -1)
    mask[:6], mask[-6:], mask[:, :6], mask[:, -6:] = 0, 0, 0, 0
    points = cv2.goodFeaturesToTrack(before, POINTS, 0.01, 14, mask=mask)
    if points is None or len(points) < ENOUGH:
      return False
    points = points.reshape(-1, 1, 2)
    there, ok, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None, **LK)
    again, back_ok, _ = cv2.calcOpticalFlowPyrLK(after, before, there, None, **LK)
    good = (ok[:, 0] == 1) & (back_ok[:, 0] == 1) & (np.hypot(*(again - points)[:, 0].T) < 0.4)
    if good.sum() < ENOUGH:
      return False
    first, second = (rays(self.view, points_[good][:, 0].astype(np.float64) * 2 + 0.5) for points_ in (points, there))
    # How the car itself turned in between is taken out: it moves everything alike, however far away.
    first = first @ turned_about(self.view.rotation[:, 2], -turned).T
    if (found := way_back(first, second, past, self.view.rotation[:, 0])) is None:
      return False
    self._aims.append(aim(found[0]))
    self.found.aims += 1
    return True

  def _look_down(self, before: np.ndarray, after: np.ndarray, gone: float, turned: float, boxes) -> bool:
    view = self.view
    corners = [(NEAR, ASIDE), (FAR, ASIDE), (FAR, -ASIDE), (NEAR, -ASIDE)]
    u, v, _ = view.project(np.array([x for x, _ in corners]), np.array([y for _, y in corners]))
    area = np.zeros(before.shape, np.uint8)
    cv2.fillConvexPoly(area, np.round(np.stack((u, v), axis=1)).astype(np.int32), 255)
    for left, top, right, bottom in boxes:
      cv2.rectangle(area, (int(left) - 8, int(top)), (int(right) + 8, int(bottom) + 12), 0, -1)
    points = cv2.goodFeaturesToTrack(before, 160, 0.004, 16, mask=area)
    if points is None or len(points) < ENOUGH:
      return False
    points = points.reshape(-1, 2).astype(np.float64)
    road = rays(view, points) @ view.rotation
    reach = view.up / np.maximum(-road[:, 2], 1e-3)
    c, s = math.cos(-turned), math.sin(-turned)
    x, side = road[:, 0] * reach + gone, road[:, 1] * reach
    guess_u, guess_v, _ = view.project(x * c - side * s, x * s + side * c)
    guess = np.stack((guess_u, guess_v), axis=1).astype(np.float32)
    there, ok, _ = cv2.calcOpticalFlowPyrLK(before, after, points.astype(np.float32).reshape(-1, 1, 2), guess.reshape(-1, 1, 2).copy(),
                                            flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK)
    again, back_ok, _ = cv2.calcOpticalFlowPyrLK(after, before, there, points.astype(np.float32).reshape(-1, 1, 2).copy(),
                                                 flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK)
    there, again = there.reshape(-1, 2), again.reshape(-1, 2)
    inside = (there > 4).all(axis=1) & (there[:, 0] < view.width - 4) & (there[:, 1] < view.height - 4)
    good = (ok[:, 0] == 1) & (back_ok[:, 0] == 1) & inside & (np.hypot(*(again - points).T) < 0.5)
    if good.sum() < ENOUGH:
      return False
    first, second = road[good], rays(view, there[good].astype(np.float64)) @ view.rotation
    first = np.stack((first[:, 0] * c - first[:, 1] * s, first[:, 0] * s + first[:, 1] * c, first[:, 2]), axis=1)
    below = (first[:, 2] < -0.02) & (second[:, 2] < -0.02)
    if below.sum() < ENOUGH or (found := road_under(first[below], second[below], gone)) is None:
      return False
    up, lean = found
    if not 0.3 < up < 3.0 or abs(lean) > 0.2:
      return False
    self._roads.append((up, self.mount.roll - lean))
    self.found.heights += 1
    return True

  def _settle(self) -> Mount | None:
    if len(self._aims) < SURE:
      return None
    aims = np.array(self._aims)
    newest = np.median(aims[-NEWEST:], axis=0)
    middle = np.median(aims, axis=0)
    spread = np.median(np.abs(aims[-NEWEST:] - newest), axis=0)
    if np.hypot(*(newest - middle)) > FAR_OFF and spread.max() < FAR_OFF / 3:
      # Somebody turned it: the old looks are about another mount.
      for old in range(len(self._aims) - NEWEST):
        del old
        self._aims.popleft()
      self._roads.clear()
      self.found.heights, self.found.moved, middle = 0, True, newest
    up, roll = self.mount.up, self.mount.roll
    if max(abs(float(middle[0]) - self.mount.pitch), abs(float(middle[1]) - self.mount.yaw)) > RETRY:
      self._roads.clear()  # they were reckoned with another aim
    elif len(self._roads) >= SURE:
      roads = np.array(self._roads)
      found_up, found_roll = (float(value) for value in np.median(roads, axis=0))
      if np.median(np.abs(roads[:, 0] - found_up)) < DOUBT * found_up:
        up, roll = up if self.height_known else found_up, found_roll
    mount = Mount(up, self.mount.back, self.mount.left, float(middle[0]), float(middle[1]), roll)
    step = max(abs(mount.pitch - self.mount.pitch), abs(mount.yaw - self.mount.yaw), abs(mount.roll - self.mount.roll))
    if step < math.radians(0.03) and abs(up - self.mount.up) < 0.006:
      return None
    self.mount, self.view = mount, camera(self.lens, mount)
    return mount
