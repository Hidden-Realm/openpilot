"""A road that is only calculated, seen by a camera on a trunk: everything in it is known, so what the programs make of it can be checked.

The road has lanes of 3.6 m with dashed white lines, solid edges and the yellow line on our left, a rough surface, and walls with a
pattern on both sides. Other cars are boxes with a windshield, headlights and a plate: enough for programs that follow pictures, not for the
detector, whose place ``boxes`` takes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from openpilot.starpilot.pine.sense.detector import Found, Looked
from openpilot.starpilot.pine.sense.fit import BODIES, BRICK, SIZES, outlines
from pine_rear.lens import HEIGHT, WIDTH, Lens, Mount, camera

LANE = 3.6
DASH, GAP = 3.05, 9.15  # m
WALL, TALL = 11.0, 5.0  # m to each side, and how tall


@dataclass
class Other:
  """A car: how far ahead of us along the road when it begins, which lane to the left of ours, and how fast."""
  start: float
  lane: float
  speed: float
  kind: str = "car"
  toward: float | None = None  # a lane it changes to
  begins: float = 0.0  # s
  lasts: float = 4.0

  def at(self, time: float, ours: float) -> tuple[float, float, float]:
    """Along the road from us, lane, and how much it is turned."""
    lane, slant = self.lane, 0.0
    if self.toward is not None and time > self.begins:
      part = min((time - self.begins) / self.lasts, 1.0)
      lane += (self.toward - self.lane) * (part * part * (3 - 2 * part))
      slant = math.atan2((self.toward - self.lane) * LANE * 6 * part * (1 - part) / self.lasts, max(self.speed, 1.0))
    return self.start + self.speed * time - ours, lane, slant


class Road:
  """``bend(s)`` is 1 / m to the left at every meter along it. We drive in the middle of lane 0."""

  def __init__(self, bend=lambda s: 0.0, length: int = 1600):
    self.s = np.arange(-200.0, length, 0.5)
    self.bends = np.array([bend(s) for s in self.s])
    self.heading = np.concatenate(((0.0,), np.cumsum(self.bends[:-1] * 0.5)))
    self.x = np.concatenate(((0.0,), np.cumsum(np.cos(self.heading[:-1]) * 0.5)))
    self.y = np.concatenate(((0.0,), np.cumsum(np.sin(self.heading[:-1]) * 0.5)))

  def at(self, s, aside=0.0):
    h = np.interp(s, self.s, self.heading)
    return np.interp(s, self.s, self.x) - aside * np.sin(h), np.interp(s, self.s, self.y) + aside * np.cos(h), h

  def seen_from(self, s: float, other_s: float, aside: float, slant: float = 0.0) -> tuple[float, float, float]:
    """x, y and direction of something, for who is at ``s`` in the middle of our lane."""
    (x0, y0, h0), (x, y, h) = self.at(s), self.at(other_s, aside)
    c, n = math.cos(h0), math.sin(h0)
    return float(c * (x - x0) + n * (y - y0)), float(-n * (x - x0) + c * (y - y0)), float(h + slant - h0)


class Scene:
  def __init__(self, road: Road, others: list[Other], *, lens: Lens | None = None, mount: Mount | None = None, speed: float = 25.0, seed: int = 3,
               coarse: bool = False):
    self.road, self.others, self.speed = road, others, speed
    self.share = 2 if coarse else 1  # the road at half the size, which is four times faster
    self.lens, self.mount = lens or Lens(), mount or Mount()
    self.camera = camera(self.lens, self.mount)
    random = np.random.default_rng(seed)
    self.random = random
    # A rough surface, coarse and fine, that repeats every 41 m
    fine = random.integers(0, 255, (2048, 2048), np.uint8)
    coarse = cv2.resize(np.pad(random.integers(0, 255, (256, 256), np.uint8), 4, mode="wrap"), (2112, 2112), interpolation=cv2.INTER_CUBIC)[32:-32, 32:-32]
    self.surface = (cv2.GaussianBlur(fine, (0, 0), 1.2, borderType=cv2.BORDER_WRAP).astype(np.float32) * 0.6 + coarse * 0.4 - 127) * 0.55 + 96
    blocks = cv2.resize(random.integers(60, 220, (24, 400), np.uint8), (4000, 240), interpolation=cv2.INTER_NEAREST)
    self.wall = cv2.GaussianBlur(blocks, (0, 0), 1.0).astype(np.float32)
    self._rays()

  def _rays(self) -> None:
    columns, rows = np.meshgrid(*((np.arange(size // self.share) + 0.5) * self.share - 0.5 for size in (WIDTH, HEIGHT)))
    out = np.maximum(np.hypot(columns - self.lens.middle[0], rows - self.lens.middle[1]), 1e-9)
    angles = np.linspace(0.0, 1.4, 2000)
    angle = np.interp(out / self.lens.focal, self.lens._far(angles), angles)
    rays = np.stack(((columns - self.lens.middle[0]) / out * np.sin(angle), (rows - self.lens.middle[1]) / out * np.sin(angle), np.cos(angle)), axis=-1)
    road = (rays @ self.camera.rotation).astype(np.float32)
    self.down = road[..., 2] < -0.004
    reach = np.where(self.down, self.mount.up / np.maximum(-road[..., 2], 1e-4), 0)
    # From the camera's view to the car's: x ahead of the comma, y to the left
    self.ground_x = -self.mount.back - road[..., 0] * reach
    self.ground_y = self.mount.left - road[..., 1] * reach
    self.sky = road

  def ours(self, time: float) -> float:
    return self.speed * time

  def turn(self, time: float) -> float:
    return self.speed * float(np.interp(self.ours(time), self.road.s, self.road.bends))

  def picture(self, time: float, cars: bool = True) -> np.ndarray:
    """What the camera itself takes, BGR."""
    s0 = self.ours(time)
    x0, y0, h0 = self.road.at(s0)
    c, n = math.cos(h0), math.sin(h0)
    x, y = x0 + c * self.ground_x - n * self.ground_y, y0 + n * self.ground_x + c * self.ground_y
    along = s0 + self.ground_x
    for _ in range(3):
      on_x, on_y, h = self.road.at(along)
      along = along + (x - on_x) * np.cos(h) + (y - on_y) * np.sin(h)
    on_x, on_y, h = self.road.at(along)
    aside = -(x - on_x) * np.sin(h) + (y - on_y) * np.cos(h)
    far = np.hypot(self.ground_x, self.ground_y)
    light = cv2.remap(self.surface, ((along * 50) % 2048).astype(np.float32), ((aside * 50) % 2048).astype(np.float32), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_WRAP)
    light = np.where(far > 40, 96 + (light - 96) * 40 / np.maximum(far, 40), light)
    picture = np.repeat(light[..., None], 3, axis=2)
    for side, dashed, color in ((-1.5, True, (225, 225, 225)), (-0.5, True, (225, 225, 225)), (0.5, True, (225, 225, 225)), (1.5, False, (60, 190, 225)),
                                (-2.5, False, (225, 225, 225))):
      soft = np.maximum(0.03, far * far / self.mount.up / self.lens.focal * 0.15)
      paint = np.clip((0.075 + soft - abs(aside - side * LANE)) / soft / 2 + 0.25, 0, 1) * (abs(aside - side * LANE) < 0.075 + soft)
      if dashed:
        paint = paint * ((along % (DASH + GAP)) < DASH)
      picture += paint[..., None] * (np.array(color, np.float32) - picture) * 0.9
    picture[abs(aside) > 2.6 * LANE] *= (0.75, 1.05, 0.85)
    self._walls(picture, s0, h0, aside)
    picture[~self.down & (self.sky[..., 2] >= 0.0) & (picture.sum(axis=-1) == 0)] = (235, 205, 170)
    picture = np.clip(picture, 0, 255).astype(np.uint8)
    if self.share > 1:
      picture = cv2.resize(picture, (WIDTH, HEIGHT))
    if cars:
      self._cars(picture, time)
    noise = self.random.integers(0, 5, (HEIGHT // 2, WIDTH // 2), np.uint8)
    return cv2.add(cv2.GaussianBlur(picture, (0, 0), 0.7), cv2.cvtColor(cv2.resize(noise, (WIDTH, HEIGHT)), cv2.COLOR_GRAY2BGR))

  def _walls(self, picture: np.ndarray, s0: float, h0: float, aside: np.ndarray) -> None:
    """Taken as running straight along the car, which is near enough for what stands far away."""
    picture[~self.down] = 0
    for side in (-1.0, 1.0):
      across = -self.sky[..., 1]
      reach = np.where(across * side > 1e-3, (side * WALL - self.mount.left) / np.where(abs(across) < 1e-4, 1e-4, across), 1e6)
      x, up = -self.mount.back - self.sky[..., 0] * reach, self.mount.up + self.sky[..., 2] * reach
      there = (up > 0) & (up < TALL) & (reach < 300)
      seen = cv2.remap(self.wall, (((s0 + x) * 20) % 4000).astype(np.float32), ((TALL - up) * 47).astype(np.float32), cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_WRAP)
      picture[there] = seen[there][:, None] * (0.9, 0.95, 1.0)

  def truth(self, time: float) -> list[tuple[int, str, float, float, float, float]]:
    """Each car's number, kind, x, y and direction from the comma, and its speed."""
    result = []
    for number, other in enumerate(self.others):
      ahead, lane, slant = other.at(time, self.ours(time))
      x, y, yaw = self.road.seen_from(self.ours(time), self.ours(time) + ahead, lane * LANE, slant)
      result.append((number, other.kind, x, y, yaw, other.speed))
    return result

  def back(self, x: float, y: float, yaw: float) -> tuple[float, float, float]:
    """As the camera has it, which looks back."""
    return -self.mount.back - x, self.mount.left - y, yaw + math.pi

  def _cars(self, picture: np.ndarray, time: float) -> None:
    real = self._real
    for _, kind, x, y, yaw, _ in sorted(self.truth(time), key=lambda one: one[2]):
      far, side, way = self.back(x, y, yaw)
      length, width, tall = SIZES[kind]
      if far < length / 2 + 0.6 or far > 110:
        continue
      c, s = math.cos(way), math.sin(way)

      def face(points, color, c=c, s=s, far=far, side=side):
        place = np.array([(far + c * a - s * b, side + s * a + c * b, z) for a, b, z in points])
        if (place[:, 0] < 0.3).any():
          return
        cv2.fillPoly(picture, [np.round(real(place) * 8).astype(np.int32)], color, cv2.LINE_8, 3)
      l, w = length / 2, width / 2
      shade = (150, 150, 160) if int(abs(x) * 7) % 2 else (150, 150, 160)
      face(((-l, -w, 0), (l, -w, 0), (l, w, 0), (-l, w, 0)), (35, 35, 35))
      for near in (-1, 1):
        if near * (-side * c + far * s) < -w:
          face(((-l, near * w, 0.25), (l, near * w, 0.25), (l, near * w, 0.95), (-l, near * w, 0.95)), (120, 120, 128))
          face(((-0.7 * l, near * w, 0.95), (0.35 * l, near * w, 0.95), (0.1 * l, near * w * 0.85, tall), (-0.5 * l, near * w * 0.85, tall)), (60, 60, 64))
      face(((l, -w, 0.25), (l, w, 0.25), (l, w, 0.95), (l, -w, 0.95)), shade)
      face(((0.35 * l, -w, 0.95), (0.35 * l, w, 0.95), (0.1 * l, 0.85 * w, tall), (0.1 * l, -0.85 * w, tall)), (70, 60, 50))
      face(((0.1 * l, -0.85 * w, tall), (0.1 * l, 0.85 * w, tall), (-0.5 * l, 0.85 * w, tall), (-0.5 * l, -0.85 * w, tall)), (165, 165, 175))
      for sign in (-1, 1):
        face(((l + 0.01, sign * w, 0.6), (l + 0.01, sign * (w - 0.4), 0.6), (l + 0.01, sign * (w - 0.4), 0.8), (l + 0.01, sign * w, 0.8)), (250, 250, 250))
      face(((l + 0.01, -0.26, 0.4), (l + 0.01, 0.26, 0.4), (l + 0.01, 0.26, 0.52), (l + 0.01, -0.26, 0.52)), (230, 230, 230))

  def _real(self, points: np.ndarray) -> np.ndarray:
    """Where points, as the camera has them, are in its own picture."""
    return self.lens.seen_at((points - (0.0, 0.0, self.mount.up)) @ self.camera.rotation.T)

  def boxes(self, time: float, miss: float = 0.0, off: float = 0.0, least: float = 14.0) -> list[Found]:
    """What a good detector would say: the outline of each car in the redrawn picture, where no nearer one hides it."""
    found, taken = [], []
    for _, kind, x, y, yaw, _ in sorted(self.truth(time), key=lambda one: -one[2]):
      far, side, way = self.back(x, y, yaw)
      if far < 1.0 or far > 110:
        continue
      left, top, right, bottom = outlines(self.camera, np.array((far,)), np.array((side,)), np.ones(1), np.array((way,)), np.array((SIZES[kind],)),
                                          np.array((BODIES.get(kind, BRICK),)), 0.0)[0].tolist()
      left, top, right, bottom = max(left, 0.0), max(top, 0.0), min(right, WIDTH), min(bottom, HEIGHT)
      if right - left < least or bottom - top < least * 0.7 or self.random.random() < miss:
        continue
      hidden = any(min(right, r) - max(left, l) > 0.7 * (right - left) and b > bottom for l, _, r, b in taken)
      taken.append((left, top, right, bottom))
      if not hidden:
        j = self.random.normal(0.0, off, 4) * (right - left) * 0.02 if off else np.zeros(4)
        found.append(Found("truck" if kind in ("truck", "bus") else "car", 0.85, left + j[0], top + j[1], right + j[2], bottom + j[3]))
    return found


class KnowsAll:
  """Stands in for the detector: the time of the picture it is asked about is told to it."""
  name = "truth"

  def __init__(self, scene: Scene, miss: float = 0.05, off: float = 1.0):
    self.scene, self.miss, self.off, self.time = scene, miss, off, 0.0

  def prepare(self, y, uv, far, twice=False):
    return self.time

  def answer(self, job):
    return self.scene.boxes(job, self.miss, self.off), Looked((0, HEIGHT), 1.5)
