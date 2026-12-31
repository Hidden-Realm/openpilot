#!/usr/bin/env python3
"""Builds assets/models.npz, the 3D shapes of the drive view. Developer tool: the comma never runs it.

Every shape is original and generic, described here as smooth implicit surfaces and meshed once:

  pip install numpy scipy scikit-image fast-simplification mapbox_earcut opencv-python-headless pillow
  python3 build_models.py

Axes: x forward, y left, z up, meters, origin on the ground at the middle of the object.
Each model is a triangle list with, per vertex, a position, a normal, a color with baked ambient
occlusion, and a material number (see ``MATERIALS``) the shader and its light switches use.
"""
from pathlib import Path
import sys

import numpy as np

# paint takes the color given when drawing; the last four glow when their light is on.
MATERIALS = ("matte", "paint", "glass", "metal", "tail", "left", "right", "head")
MATTE, PAINT, GLASS, METAL, TAIL, LEFT, RIGHT, HEAD = range(len(MATERIALS))
# Parts lie on the body in thin layers, in this order, so nothing flickers through.
LIFT = {PAINT: 0.0, METAL: 0.006, GLASS: 0.012, TAIL: 0.011, HEAD: 0.011, LEFT: 0.015, RIGHT: 0.015}
OUT = Path(__file__).with_name("assets") / "models.npz"


def smax(a, b, k):
  h = np.clip(0.5 + 0.5 * (a - b) / k, 0, 1)
  return b + (a - b) * h + k * h * (1 - h)


def smin(a, b, k):
  return -smax(-a, -b, k)


def curve(xs, ys):
  from scipy.interpolate import PchipInterpolator
  order = np.argsort(xs)
  interpolate = PchipInterpolator(np.array(xs)[order], np.array(ys)[order], extrapolate=True)
  low, high = min(xs), max(xs)
  return lambda x: interpolate(np.clip(x, low, high))


class Car:
  """One car body: side profile, plan outline and a cross-section, blended smoothly."""

  def __init__(self, *, length, width, front_axle, rear_axle, wheel, hood, roof, belt_half, roof_half, nose_bow, tail_bow, nose_taper, tail_taper,
               tail_z, head_z, rear_glass, front_glass, side_glass, pillar, clearance=0.18):
    self.half_length, self.half_width = length / 2, width / 2
    self.axles, self.wheel = (front_axle, rear_axle), wheel
    self.hood, self.roof = curve(*zip(*hood, strict=True)), curve(*zip(*roof, strict=True))
    self.belt_half, self.roof_half = belt_half, roof_half
    self.nose_bow, self.tail_bow, self.clearance = nose_bow, tail_bow, clearance
    self.nose_taper, self.tail_taper = nose_taper, tail_taper
    self.tail_z, self.head_z = tail_z, head_z
    self.rear_glass, self.front_glass, self.side_glass, self.pillar = rear_glass, front_glass, side_glass, pillar
    self.roof_top = max(z for _, z in roof)
    self.roof_span = min(x for x, _ in roof), max(x for x, _ in roof)

  def shell(self, x, y, z):
    ay = np.abs(y)
    across = np.clip(ay / self.half_width, 0, 1.1)
    front = x > 0
    # Plan outline: the sides taper gently toward the ends, and the bumpers bow outward at the middle.
    taper = np.clip((np.abs(x) - 0.9) / (self.half_length - 0.9), 0, 1.1) ** 2
    outline = self.half_width - np.where(front, self.nose_taper, self.tail_taper) * taper
    bow = np.where(front, self.nose_bow, self.tail_bow) * across ** 2.6
    # Bumpers lean in above and below their most forward line.
    lean = np.where(front, 0.16 * np.clip((z - 0.50) / 0.35, -0.8, 1.2) ** 2, 0.05 * np.clip((z - 0.58) / 0.4, -1, 1) ** 2)
    # Sides: fullest near the wheel centers, tucked at the sill and the shoulder, with one soft crease.
    section = 0.055 * np.clip((z - 0.55) / 0.42, -1, 1.2) ** 2 + 0.012 * np.exp(-((z - 0.70) / 0.05) ** 2)
    side = ay - (outline - section)
    ends = np.abs(x) - (self.half_length - bow - lean)
    crown = 0.045 * (ay / self.half_width) ** 2
    top = z - (self.hood(x) - crown)
    bottom = self.clearance + 0.05 * np.clip(np.abs(x) - self.half_length * 0.72, 0, 1) - z
    body = smax(smax(smax(side, ends, 0.17), top, 0.075), bottom, 0.05)
    # Fender bulges over the wheels.
    for axle in self.axles:
      bulge = np.sqrt((x - axle) ** 2 + (z - self.wheel) ** 2) - (self.wheel + 0.095)
      flare = smax(smax(smax(bulge, ay - (self.half_width + 0.004), 0.03), 0.55 - ay, 0.05), bottom, 0.03)
      body = smin(body, flare, 0.045)
    return body

  def cabin(self, x, y, z):
    ay = np.abs(y)
    belt = self.hood(np.clip(x, *self.roof_span))
    rise = np.clip((z - belt) / (self.roof_top - belt), -0.3, 1.15)
    half = self.belt_half + (self.roof_half - self.belt_half) * np.clip(rise, 0, 1.15) ** 1.25
    # The cabin narrows a little toward both ends.
    middle = sum(self.roof_span) / 2
    half = half - 0.10 * np.clip(np.abs(x - middle) / (self.roof_span[1] - self.roof_span[0]) * 2, 0, 1) ** 2.5
    top = z - (self.roof(x) - 0.05 * (ay / self.belt_half) ** 2)
    ends = np.maximum(x - self.roof_span[1], self.roof_span[0] - x)
    return np.maximum(smax(smax(ay - half, top, 0.085), belt - 0.15 - z, 0.03), ends)

  def arches(self, x, y, z):
    ay = np.abs(y)
    cut = np.full(np.broadcast(x, y, z).shape, 1e3)
    for axle in self.axles:
      cut = np.minimum(cut, np.maximum(np.sqrt((x - axle) ** 2 + (z - self.wheel) ** 2) - (self.wheel + 0.045), 0.52 - ay))
    return cut

  def solid(self, x, y, z):
    whole = smin(self.shell(x, y, z), self.cabin(x, y, z), 0.035)
    return smax(whole, -self.arches(x, y, z), 0.012)

  def side_window(self, x, y, z, inset=0.0):
    """Negative inside the side glass outline (all doors together)."""
    belt = self.hood(np.clip(x, *self.roof_span)) + 0.035 + inset
    front, rear = self.side_glass
    top = self.roof(x) - 0.105 - inset
    ends = np.maximum(x - (front - inset), (rear + inset) - x)
    return np.maximum(np.maximum(belt - z, z - top), np.maximum(ends, 0.42 - np.abs(y)))

  def end_window(self, x, y, z, span):
    if span is None:
      return np.full(np.broadcast(x, y, z).shape, 1e3)
    rear, front = span
    belt = self.hood(np.clip(x, *self.roof_span))
    rise = np.clip((z - belt) / (self.roof_top - belt), 0, 1)
    half = self.belt_half + (self.roof_half - self.belt_half) * rise ** 1.25 - 0.135
    return np.maximum(np.maximum(x - front, rear - x), np.maximum(np.abs(y) - half, belt + 0.012 - z))


def grid(bounds, step):
  axes = [np.arange(low, high + step, step, dtype=np.float32) for low, high in bounds]
  return axes, np.meshgrid(*axes, indexing="ij", sparse=True)


def tight_bounds(field, bounds, coarse=0.03):
  """The part of ``bounds`` a small shape occupies, so it can be meshed finely."""
  axes, (x, y, z) = grid(bounds, coarse)
  near = np.broadcast_to(field(x, y, z), tuple(len(axis) for axis in axes)) < coarse
  result = []
  for axis in range(3):
    used = np.flatnonzero(near.any(axis=tuple(other for other in range(3) if other != axis)))
    result.append((float(axes[axis][used[0]]) - coarse, float(axes[axis][used[-1]]) + coarse))
  return tuple(result)


def surface(field, bounds, step, faces=None, hidden=None):
  import fast_simplification
  from skimage.measure import marching_cubes
  axes, (x, y, z) = grid(bounds, step)
  values = np.broadcast_to(field(x, y, z), tuple(len(axis) for axis in axes)).astype(np.float32)
  points, triangles, _, _ = marching_cubes(values, 0.0, spacing=(step,) * 3)
  points = points + np.array([axis[0] for axis in axes])
  if hidden is not None:
    buried = hidden(points)
    triangles = triangles[~buried[triangles].all(axis=1)]
    used, triangles = np.unique(triangles, return_inverse=True)
    points, triangles = points[used], triangles.reshape(-1, 3)
  if faces and len(triangles) > faces:
    points, triangles = fast_simplification.simplify(points.astype(np.float32), triangles.astype(np.int32), target_count=faces, agg=5)
  return points.astype(np.float64), triangles.astype(np.int64)


def gradient(field, points, step=0.006):
  result = np.empty_like(points)
  for axis in range(3):
    offset = np.zeros(3)
    offset[axis] = step
    a, b = points + offset, points - offset
    result[:, axis] = field(a[:, 0], a[:, 1], a[:, 2]) - field(b[:, 0], b[:, 1], b[:, 2])
  return result / np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-9)


def settle(field, points, level, step=0.004):
  """Move points straight onto the surface where ``field`` equals ``level``."""
  for _ in range(4):
    slope = np.empty_like(points)
    for axis in range(3):
      offset = np.zeros(3)
      offset[axis] = step
      a, b = points + offset, points - offset
      slope[:, axis] = (field(a[:, 0], a[:, 1], a[:, 2]) - field(b[:, 0], b[:, 1], b[:, 2])) / (2 * step)
    error = field(points[:, 0], points[:, 1], points[:, 2]) - level
    move = slope * (error / np.maximum((slope ** 2).sum(1), 0.05))[:, None]
    points = points - np.clip(move, -0.02, 0.02)
  return points


def occlusion(field, points, normals):
  """How open the sky above each point is: 1 fully lit, lower in creases, under the sills and in the arches."""
  rng = np.random.default_rng(4)
  directions = rng.normal(size=(48, 3))
  directions /= np.linalg.norm(directions, axis=1, keepdims=True)
  open_sky, weight = np.zeros(len(points)), np.zeros(len(points))
  for direction in directions:
    facing = normals @ direction
    use = facing > 0.05
    blocked = np.zeros(len(points), bool)
    for distance in (0.03, 0.07, 0.13, 0.22, 0.35, 0.55):
      p = points + normals * 0.012 + direction * distance
      blocked |= (field(p[:, 0], p[:, 1], p[:, 2]) < -0.002) | (p[:, 2] < 0)
    open_sky += np.where(use & ~blocked, facing, 0)
    weight += np.where(use, facing, 0)
  return 0.30 + 0.70 * np.clip(open_sky / np.maximum(weight, 1e-6), 0, 1)


def orient(points, triangles, normals):
  a, b, c = (points[triangles[:, i]] for i in range(3))
  flipped = (np.cross(b - a, c - a) * normals[triangles].sum(1)).sum(1) < 0
  triangles[flipped] = triangles[flipped][:, ::-1]
  return triangles


class Builder:
  def __init__(self):
    self.parts = []

  def add(self, points, triangles, normals, color, material, shade=None):
    points, normals = np.asarray(points, float), np.asarray(normals, float)
    triangles = orient(points, np.array(triangles, np.int64), normals)
    shade = np.ones(len(points)) if shade is None else shade
    rgba = np.empty((len(points), 4))
    rgba[:, :3], rgba[:, 3] = color, shade
    self.parts.append((points, normals, rgba, np.full(len(points), material), triangles))

  def box(self, center, size, color, material=MATTE, bevel=0.0):
    points, normals, triangles = [], [], []
    center, half = np.array(center, float), np.array(size, float) / 2
    for axis in range(3):
      for sign in (-1, 1):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        normal = np.zeros(3)
        normal[axis] = sign
        start = len(points)
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
          p = normal * half
          p[u], p[v] = a * (half[u] - bevel), b * (half[v] - bevel)
          points.append(center + p)
          normals.append(normal)
        triangles += [(start, start + 1, start + 2), (start, start + 2, start + 3)]
    self.add(points, triangles, normals, color, material)

  def cylinder(self, a, b, radius, color, material=MATTE, sides=20, caps=True, end_radius=None):
    a, b = np.array(a, float), np.array(b, float)
    end_radius = radius if end_radius is None else end_radius
    along = (b - a) / np.linalg.norm(b - a)
    u = np.cross(along, (0, 0, 1) if abs(along[2]) < 0.9 else (1, 0, 0))
    u /= np.linalg.norm(u)
    v = np.cross(along, u)
    angles = np.arange(sides) * 2 * np.pi / sides
    ring = np.outer(np.cos(angles), u) + np.outer(np.sin(angles), v)
    points = np.vstack([a + ring * radius, b + ring * end_radius])
    triangles = [t for i in range(sides) for t in ((i, (i + 1) % sides, sides + i), ((i + 1) % sides, sides + (i + 1) % sides, sides + i))]
    self.add(points, triangles, np.vstack([ring, ring]), color, material)
    if caps:
      for center, normal, r in ((a, -along, radius), (b, along, end_radius)):
        self.disc(center, normal, r, color, material, sides)

  def disc(self, center, normal, radius, color, material=MATTE, sides=20, turn=0.0, squash=1.0):
    center, normal = np.array(center, float), np.array(normal, float)
    normal /= np.linalg.norm(normal)
    u = np.cross((0, 0, 1) if abs(normal[2]) < 0.9 else (1, 0, 0), normal)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    angles = np.arange(sides) * 2 * np.pi / sides + turn
    ring = center + np.outer(np.cos(angles), u) * radius + np.outer(np.sin(angles), v) * radius * squash
    points = np.vstack([center, ring])
    self.add(points, [(0, 1 + i, 1 + (i + 1) % sides) for i in range(sides)], np.tile(normal, (sides + 1, 1)), color, material)

  def build(self):
    points = np.vstack([p[0] for p in self.parts]).astype(np.float32)
    normals = np.vstack([p[1] for p in self.parts])
    colors = np.vstack([p[2] for p in self.parts])
    materials = np.concatenate([p[3] for p in self.parts])
    offsets = np.cumsum([0] + [len(p[0]) for p in self.parts[:-1]])
    triangles = np.vstack([p[4] + offset for p, offset in zip(self.parts, offsets, strict=True)])
    if len(points) > 65535:
      raise ValueError("Too many vertices for a 16-bit index")
    packed = np.zeros(len(points), dtype=[("position", "<f4", 3), ("normal", "i1", 4), ("color", "u1", 4)])
    packed["position"] = points
    packed["normal"][:, :3] = np.round(normals * 127)
    packed["normal"][:, 3] = materials
    packed["color"] = np.round(np.clip(colors, 0, 1) * 255)
    return packed, triangles.astype(np.uint16)


def build_car(car: Car, *, faces, step, spoiler=False, more=None, far=False):
  b = Builder()
  if more is not None:
    more(b)
  half = car.half_length + 0.06
  bounds = ((-half, half), (-car.half_width - 0.05, car.half_width + 0.05), (0.08, car.roof_top + 0.05))
  dark, trim = (0.035, 0.037, 0.042), (0.055, 0.057, 0.063)

  solid = car_solid = car.solid

  def diffuser(x, y, z):
    return np.maximum(np.maximum(x + car.half_length - 0.34, z - 0.36 - 0.05 * np.abs(y)), np.abs(y) - 0.66)

  def add_shell(field, color, material, target, extra=0.0):
    whole = field is car_solid
    region = bounds if whole else tight_bounds(field, bounds)
    # Small parts are cut out of the body as solid chunks; only their outer skin is kept.
    points, triangles = surface(field, region, step if whole else min(step, 0.010), target,
                                None if whole else lambda p: solid(p[:, 0], p[:, 1], p[:, 2]) < -0.006)
    if whole:  # nothing is left under the glass and the lower trim, so it cannot poke through them
      x, y, z = points.T
      covered = np.minimum(car.side_window(x, y, z, 0.012), np.minimum(car.end_window(x, y, z, car.front_glass), car.end_window(x, y, z, car.rear_glass)))
      covered = np.minimum(covered, diffuser(x, y, z)) < -0.022
      triangles = triangles[~covered[triangles].all(axis=1)]
      used, triangles = np.unique(triangles, return_inverse=True)
      points, triangles = points[used], triangles.reshape(-1, 3)
    points = settle(car.solid, points, 0.0)
    normals = gradient(car.solid, points)
    points = points + normals * (LIFT[material] + extra)
    shade = occlusion(car.solid, points, normals)
    if whole:  # the inside of the wheel arches is black liner, not paint
      liner = np.abs(car.arches(points[:, 0], points[:, 1], points[:, 2])) < 0.016
      color = np.where((liner & (np.abs(points[:, 1]) < car.half_width - 0.025))[:, None], 0.04, 1.0)
    b.add(points, triangles, normals, color, material, shade)

  # The dark band around all side glass, then the glass itself: crisp edges with no textures.
  add_shell(solid, (1, 1, 1), PAINT, faces)
  add_shell(lambda x, y, z: np.maximum(solid(x, y, z) - 0.012, car.side_window(x, y, z, -0.018)), trim, METAL, faces // 9)
  add_shell(lambda x, y, z: np.maximum(solid(x, y, z) - 0.012, np.maximum(car.side_window(x, y, z), 0.022 - np.abs(x - car.pillar))),
            dark, GLASS, faces // 9)
  for span in (car.front_glass, car.rear_glass):
    if span is None:
      continue
    add_shell(lambda x, y, z, span=span: np.maximum(solid(x, y, z) - 0.012, car.end_window(x, y, z, span)), dark, GLASS, faces // 3)

  # Lower trim: sills, a rear diffuser and the front intake.
  add_shell(lambda x, y, z: np.maximum(solid(x, y, z) - 0.012, np.maximum(z - (car.clearance + 0.085), np.abs(x) - car.half_length * 0.98)),
            trim, METAL, faces // 9)
  add_shell(lambda x, y, z: np.maximum(solid(x, y, z) - 0.012, diffuser(x, y, z)),
            trim, METAL, faces // 9, 0.008)
  add_shell(lambda x, y, z: np.maximum(solid(x, y, z) - 0.012,
                                      np.maximum(np.maximum(car.half_length - 0.35 - x, np.abs(z - 0.44) - 0.105 + 0.05 * np.abs(y)), np.abs(y) - 0.56)),
            dark, METAL, faces // 18)

  # Lights: slim wraparound units front and rear, with the turn signals at their outer ends.
  tail, head = car.tail_z, car.head_z
  def rear_lamp(x, y, z, low, high, thin=0.0):
    ay = np.abs(y)
    droop = tail - 0.03 * np.clip((ay - 0.45) / 0.4, 0, 1)
    size = 0.042 - thin + 0.022 * np.clip((ay - 0.35) / 0.4, 0, 1)
    return np.maximum(np.maximum(np.maximum(x + car.half_length - 0.55, np.abs(z - droop) - size), low - ay), ay - high)
  add_shell(lambda x, y, z: np.maximum(solid(x, y, z) - 0.012, rear_lamp(x, y, z, -1, 2, -0.014)), dark, METAL, faces // 14)
  add_shell(lambda x, y, z: np.maximum(solid(x, y, z) - 0.012, rear_lamp(x, y, z, 0.34, 2)), (0.50, 0.02, 0.03), TAIL, faces // 14)
  add_shell(lambda x, y, z: np.maximum(solid(x, y, z) - 0.012, rear_lamp(x, y, z, -1, 0.37, 0.026)), (0.42, 0.02, 0.03), TAIL, faces // 24)
  def front_lamp(x, y, z, thin=0.0):
    ay = np.abs(y)
    line = head + 0.05 * np.clip((ay - 0.45) / 0.4, 0, 1)
    return np.maximum(np.maximum(car.half_length - 0.62 - x, np.abs(z - line) - 0.045 + thin), 0.42 - ay)
  add_shell(lambda x, y, z: np.maximum(solid(x, y, z) - 0.012, front_lamp(x, y, z, -0.012)), dark, METAL, faces // 18)
  add_shell(lambda x, y, z: np.maximum(solid(x, y, z) - 0.012, front_lamp(x, y, z, 0.012)), (0.80, 0.86, 0.92), HEAD, faces // 18)
  for sign, material in ((1, LEFT), (-1, RIGHT)):
    add_shell(lambda x, y, z, sign=sign: np.maximum(solid(x, y, z) - 0.012, np.maximum(rear_lamp(x, y, z, 0.60, 2, 0.036), -sign * y)),
              (0.45, 0.16, 0.02), material, faces // 30)
    add_shell(lambda x, y, z, sign=sign: np.maximum(solid(x, y, z) - 0.012, np.maximum(np.maximum(front_lamp(x, y, z, 0.030), 0.66 - np.abs(y)), -sign * y)),
              (0.55, 0.24, 0.04), material, faces // 30)

  # A blank license plate in the middle of the tail.
  plate_z = car.tail_z - 0.20
  add_shell(lambda x, y, z: np.maximum(solid(x, y, z) - 0.012,
                                      np.maximum(np.maximum(x + car.half_length * 0.8, np.abs(z - plate_z) - 0.062), np.abs(y) - 0.165)),
            (0.30, 0.31, 0.33), METAL, faces // 40)

  if far:  # from far away: plain wheels, and nothing too small to see
    add_wheels(b, car.axles, car.wheel, car.half_width - 0.01, 0.22)
    return b.build()

  # Mirrors.
  mirror_x, mirror_z = car.front_glass[0] + 0.42, float(car.hood(car.front_glass[0] + 0.42)) + 0.11
  for sign in (-1, 1):
    center = np.array((mirror_x, sign * (car.half_width + 0.075), mirror_z))
    def mirror(x, y, z, c=center):
      return (np.sqrt(((x - c[0]) / 0.095) ** 2 + ((y - c[1]) / 0.125) ** 2 + ((z - c[2]) / 0.072) ** 2) - 1) * 0.08
    region = tuple((c - s, c + s) for c, s in zip(center, (0.13, 0.16, 0.10), strict=True))
    points, triangles = surface(mirror, region, 0.016, 260)
    b.add(points, triangles, gradient(mirror, points), (1, 1, 1), PAINT, np.full(len(points), 0.9))
    b.box((mirror_x + 0.01, sign * (car.half_width - 0.03), mirror_z - 0.045), (0.05, 0.16, 0.022), trim, METAL)

  # A shark-fin antenna and, on the sporty body, a small lip on the tail.
  fin_x = car.roof_span[0] * 0.35
  fin_z = float(car.roof(fin_x))
  def fin(x, y, z):
    return np.maximum(np.maximum(np.abs(y) - 0.018, z - (fin_z + 0.055 - 0.42 * np.abs(x - fin_x + 0.03) * (x > fin_x - 0.03))), np.abs(x - fin_x) - 0.11)
  points, triangles = surface(fin, ((fin_x - 0.14, fin_x + 0.14), (-0.04, 0.04), (fin_z - 0.06, fin_z + 0.08)), 0.009, 120)
  b.add(points, triangles, gradient(fin, points), (1, 1, 1), PAINT)
  if spoiler:
    edge = -car.half_length + 0.10
    deck = float(car.hood(edge))
    def lip(x, y, z):
      bend = edge + 0.16 * (np.abs(y) / 0.7) ** 2.4
      height = deck + 0.012 - 0.18 * (x - bend) - 0.03 * (np.abs(y) / 0.7) ** 2
      return smax(np.maximum(np.abs(x - bend) - 0.055, np.abs(y) - 0.70), np.abs(z - height) - 0.014, 0.01)
    points, triangles = surface(lip, ((edge - 0.08, edge + 0.26), (-0.76, 0.76), (deck - 0.12, deck + 0.10)), 0.010, 500)
    b.add(points, triangles, gradient(lip, points), dark, METAL)

  # Wheels: rounded tire, dished rim and ten spokes.
  for axle in car.axles:
    for sign in (-1, 1):
      face = sign * (car.half_width - 0.035)
      center = np.array((axle, face - sign * 0.11, car.wheel))
      def tire(x, y, z, c=center):
        r = np.sqrt((x - c[0]) ** 2 + (z - c[2]) ** 2)
        return smax(smax(r - car.wheel, np.abs(y - c[1]) - 0.108, 0.035), car.wheel * 0.70 - r, 0.012)
      region = ((axle - car.wheel - 0.03, axle + car.wheel + 0.03), (min(center[1] - 0.14, center[1] + 0.14), max(center[1] - 0.14, center[1] + 0.14)),
                (0.0, car.wheel * 2 + 0.03))
      points, triangles = surface(tire, region, 0.018, 900)
      b.add(points, triangles, gradient(tire, points), (0.040, 0.041, 0.045), MATTE)
      out = np.array((0, sign, 0))
      b.disc(center + out * 0.030, out, car.wheel * 0.72, (0.045, 0.047, 0.052), METAL, 36)
      for index in range(5):
        for split in (-0.13, 0.13):
          angle = index * 2 * np.pi / 5 + np.pi / 2
          inner, outer = 0.05, car.wheel * 0.71
          points, normals = [], []
          for radius, depth in ((inner, 0.075), (outer, 0.092)):
            for side in (-1, 1):
              turn = angle + (split if radius == outer else split * 0.6) + side * (0.052 if radius == outer else 0.32)
              points.append(center + out * depth + np.array((np.cos(turn), 0, np.sin(turn))) * radius)
              normals.append(out + 0.3 * side * np.array((-np.sin(turn), 0, np.cos(turn))))
          b.add(points, [(0, 1, 2), (1, 3, 2)], np.array(normals) / np.linalg.norm(normals, axis=1, keepdims=True), (0.40, 0.42, 0.46), METAL)
      b.disc(center + out * 0.095, out, 0.055, (0.16, 0.17, 0.19), METAL, 20)
  return b.build()


def liftback():
  """The own car: a low five-door liftback."""
  return Car(length=4.70, width=1.83, front_axle=1.42, rear_axle=-1.33, wheel=0.335,
             hood=((-2.42, 0.93), (-2.20, 1.01), (-1.75, 1.01), (-0.8, 0.965), (0.3, 0.945), (1.05, 0.925), (1.65, 0.835), (2.10, 0.715), (2.40, 0.58)),
             roof=((-2.05, 1.01), (-1.75, 1.10), (-1.25, 1.265), (-0.65, 1.375), (-0.15, 1.405), (0.30, 1.375), (0.70, 1.215), (1.22, 0.90)),
             belt_half=0.80, roof_half=0.585, nose_bow=0.30, tail_bow=0.15, nose_taper=0.10, tail_taper=0.07, tail_z=0.845, head_z=0.655,
             rear_glass=(-1.86, -0.86), front_glass=(0.34, 1.12), side_glass=(0.80, -1.42), pillar=-0.27)


def crossover():
  """Everyone else: a taller, neutral five-door that reads as "a vehicle" at any distance."""
  return Car(length=4.62, width=1.86, front_axle=1.40, rear_axle=-1.32, wheel=0.355,
             hood=((-2.38, 1.00), (-2.15, 1.09), (-1.6, 1.075), (-0.5, 1.045), (0.5, 1.030), (1.10, 1.015), (1.70, 0.945), (2.08, 0.845), (2.36, 0.70)),
             roof=((-2.22, 1.05), (-2.02, 1.30), (-1.80, 1.545), (-1.25, 1.635), (-0.45, 1.665), (0.15, 1.63), (0.62, 1.42), (1.24, 0.99)),
             belt_half=0.825, roof_half=0.645, nose_bow=0.24, tail_bow=0.10, nose_taper=0.09, tail_taper=0.05, tail_z=0.985, head_z=0.785,
             rear_glass=(-2.16, -1.80), front_glass=(0.22, 1.14), side_glass=(0.76, -1.86), pillar=-0.28, clearance=0.21)


def van():
  """A tall delivery van; the windows of its rear doors are flat panes."""
  car = Car(length=5.70, width=2.00, front_axle=1.85, rear_axle=-1.65, wheel=0.36,
             hood=((-2.85, 1.15), (-2.6, 1.22), (-1.6, 1.22), (0.5, 1.20), (1.55, 1.18), (2.15, 1.05), (2.55, 0.92), (2.80, 0.76)),
             roof=((-2.80, 1.20), (-2.74, 1.90), (-2.62, 2.32), (-2.0, 2.42), (-0.5, 2.45), (0.75, 2.40), (1.25, 2.12), (1.95, 1.12)),
             belt_half=0.93, roof_half=0.82, nose_bow=0.22, tail_bow=0.05, nose_taper=0.08, tail_taper=0.02, tail_z=1.08, head_z=0.86,
             rear_glass=None, front_glass=(0.86, 1.86), side_glass=(1.48, 0.42), pillar=9.0, clearance=0.20)

  def panes(b):
    for sign in (-1, 1):
      b.box((-2.79, sign * 0.37, 1.86), (0.08, 0.60, 0.52), (0.035, 0.037, 0.042), GLASS)
  return car, panes


def pickup():
  """A crew-cab pickup; its open bed is a dark panel set into the body."""
  car = Car(length=5.75, width=2.00, front_axle=1.82, rear_axle=-1.72, wheel=0.40,
            hood=((-2.88, 1.16), (-2.75, 1.27), (-1.6, 1.27), (-0.5, 1.24), (0.6, 1.23), (1.15, 1.22), (1.9, 1.17), (2.45, 1.09), (2.82, 0.90)),
            roof=((-0.98, 1.22), (-0.90, 1.55), (-0.72, 1.83), (-0.2, 1.90), (0.45, 1.88), (0.80, 1.70), (1.38, 1.18)),
            belt_half=0.90, roof_half=0.72, nose_bow=0.16, tail_bow=0.05, nose_taper=0.06, tail_taper=0.02, tail_z=1.08, head_z=0.95,
            rear_glass=(-1.05, -0.66), front_glass=(0.52, 1.30), side_glass=(1.0, -0.80), pillar=0.10, clearance=0.28)

  def bed(b):
    b.box((-1.90, 0, 1.262), (1.60, 1.62, 0.05), (0.030, 0.031, 0.034), MATTE)
  return car, bed


def rounded_box(center, size, corner):
  center, half = np.array(center, float), np.array(size, float) / 2
  return lambda x, y, z: smax(smax(np.abs(x - center[0]) - half[0], np.abs(y - center[1]) - half[1], corner), np.abs(z - center[2]) - half[2], corner)


def add_solid(b, field, bounds, step, faces, color, material=MATTE):
  points, triangles = surface(field, bounds, step, faces)
  normals = gradient(field, points)
  b.add(points, triangles, normals, color, material, occlusion(field, points, normals))


def add_box(b, center, size, corner, color, material=PAINT, faces=700, step=0.05):
  bounds = tuple((c - s / 2 - 0.08, c + s / 2 + 0.08) for c, s in zip(center, size, strict=True))
  add_solid(b, rounded_box(center, size, corner), bounds, step, faces, color, material)


def add_wheels(b, places, radius, half_width, thick=0.26):
  for x in places:
    for sign in (-1, 1):
      b.cylinder((x, sign * (half_width - thick), radius), (x, sign * half_width, radius), radius, (0.040, 0.041, 0.045), MATTE, 22)
      b.disc((x, sign * (half_width + 0.004), radius), (0, sign, 0), radius * 0.58, (0.34, 0.35, 0.38), METAL, 20)


def add_tail(b, x, half_width, z, size=(0.16, 0.24)):
  for sign, material in ((1, LEFT), (-1, RIGHT)):
    b.box((x, sign * (half_width - 0.16), z), (0.03, *size), (0.50, 0.02, 0.03), TAIL)
    b.box((x, sign * (half_width - 0.16), z - 0.20), (0.03, size[0], 0.09), (0.45, 0.16, 0.02), material)


def truck():
  """A box truck: cab, cargo box, and lights low on the frame."""
  b = Builder()
  dark = (0.035, 0.037, 0.042)
  add_box(b, (-1.05, 0, 2.18), (6.2, 2.45, 2.45), 0.05, (1, 1, 1), PAINT, 500)
  add_box(b, (3.15, 0, 1.55), (1.75, 2.15, 1.95), 0.28, (0.9, 0.9, 0.92), PAINT, 900, 0.04)
  add_box(b, (-0.2, 0, 0.82), (7.4, 0.95, 0.30), 0.03, dark, METAL, 200)
  b.box((4.0, 0, 1.92), (0.10, 1.75, 0.72), dark, GLASS)
  for sign in (-1, 1):
    b.box((3.35, sign * 1.075, 1.92), (0.80, 0.03, 0.60), dark, GLASS)
    b.box((4.02, sign * 0.80, 1.05), (0.05, 0.34, 0.18), (0.80, 0.86, 0.92), HEAD)
  b.box((-4.16, 0, 2.20), (0.02, 2.10, 2.15), (0.62, 0.63, 0.66), METAL)
  b.box((-4.10, 0, 0.62), (0.10, 2.20, 0.14), dark, METAL)
  add_tail(b, -4.17, 1.22, 0.92)
  add_wheels(b, (3.05, -2.75), 0.48, 1.12)
  return b.build()


def bus():
  b = Builder()
  dark = (0.035, 0.037, 0.042)
  add_box(b, (0, 0, 1.72), (11.4, 2.52, 2.78), 0.20, (1, 1, 1), PAINT, 1400, 0.06)
  for sign in (-1, 1):
    b.box((-0.2, sign * 1.262, 2.15), (10.2, 0.02, 0.88), dark, GLASS)
    b.box((5.70, sign * 0.92, 0.85), (0.05, 0.36, 0.20), (0.80, 0.86, 0.92), HEAD)
  b.box((5.71, 0, 2.05), (0.03, 2.15, 1.30), dark, GLASS)
  b.box((-5.71, 0, 2.30), (0.03, 1.90, 0.70), dark, GLASS)
  add_tail(b, -5.715, 1.24, 1.15, (0.20, 0.34))
  add_wheels(b, (3.55, -2.75), 0.50, 1.24)
  return b.build()


def stick(a, b, radius, end_radius=None):
  """A limb: a line with a round thickness."""
  a, b = np.array(a, float), np.array(b, float)
  end_radius = radius if end_radius is None else end_radius

  def field(x, y, z):
    along = np.clip(((x - a[0]) * (b[0] - a[0]) + (y - a[1]) * (b[1] - a[1]) + (z - a[2]) * (b[2] - a[2])) / ((b - a) ** 2).sum(), 0, 1)
    return np.sqrt(sum((v - (p + along * (q - p))) ** 2 for v, p, q in zip((x, y, z), a, b, strict=True))) - (radius + (end_radius - radius) * along)
  return field


def figure(limbs, blend=0.05):
  def field(x, y, z):
    value = limbs[0](x, y, z)
    for limb in limbs[1:]:
      value = smin(value, limb(x, y, z), blend)
    return value
  return field


def person():
  b = Builder()
  limbs = [stick((0.10, 0.10, 0.06), (0.0, 0.09, 0.86), 0.065, 0.095), stick((-0.14, -0.10, 0.06), (0.0, -0.09, 0.86), 0.065, 0.095),
           stick((0, 0, 0.92), (0, 0, 1.38), 0.145, 0.175), stick((0, 0.21, 1.38), (-0.06, 0.25, 0.88), 0.060, 0.045),
           stick((0, -0.21, 1.38), (0.10, -0.25, 0.88), 0.060, 0.045), stick((0, 0, 1.45), (0, 0, 1.52), 0.06)]
  add_solid(b, figure(limbs), ((-0.4, 0.4), (-0.42, 0.42), (-0.02, 1.62)), 0.022, 1500, (0.42, 0.50, 0.62))
  add_solid(b, stick((0.01, 0, 1.63), (0.0, 0, 1.68), 0.105), ((-0.16, 0.16), (-0.16, 0.16), (1.48, 1.84)), 0.018, 400, (0.62, 0.64, 0.68))
  return b.build()


def rider(b, saddle, hands, feet):
  """Someone sitting on two wheels, leaning forward to the handlebar."""
  x, z = saddle
  shoulder = (x + 0.34, z + 0.52)
  limbs = [stick((x, 0, z + 0.10), (shoulder[0], 0, shoulder[1]), 0.15, 0.17)]
  for sign in (-1, 1):
    limbs += [stick((shoulder[0], sign * 0.20, shoulder[1]), (hands[0], sign * 0.27, hands[1]), 0.06, 0.045),
              stick((x, sign * 0.10, z + 0.05), (x + 0.42, sign * 0.17, z - 0.06), 0.095, 0.075),
              stick((x + 0.42, sign * 0.17, z - 0.06), (feet[0], sign * 0.15, feet[1]), 0.07, 0.055)]
  add_solid(b, figure(limbs), ((x - 0.35, hands[0] + 0.15), (-0.42, 0.42), (feet[1] - 0.12, shoulder[1] + 0.25)), 0.024, 1500, (0.42, 0.50, 0.62))
  head = (shoulder[0] + 0.10, shoulder[1] + 0.29)
  around = ((head[0] - 0.2, head[0] + 0.2), (-0.2, 0.2), (head[1] - 0.2, head[1] + 0.22))
  add_solid(b, stick((head[0], 0, head[1]), (head[0] - 0.03, 0, head[1] + 0.03), 0.135), around, 0.02, 400, (0.70, 0.72, 0.76), METAL)


def hoop(b, x, radius, thick):
  add_solid(b, lambda px, py, pz: np.sqrt((np.sqrt((px - x) ** 2 + (pz - radius) ** 2) - radius + thick) ** 2 + py ** 2) - thick,
            ((x - radius - 0.03, x + radius + 0.03), (-thick - 0.03, thick + 0.03), (-0.02, 2 * radius + 0.03)),
            max(thick / 2.2, 0.012), 700, (0.040, 0.041, 0.045))


def motorcycle():
  b = Builder()
  for x in (0.74, -0.72):
    hoop(b, x, 0.31, 0.07)
    b.disc((x, 0.03, 0.31), (0, 1, 0), 0.17, (0.34, 0.35, 0.38), METAL)
    b.disc((x, -0.03, 0.31), (0, -1, 0), 0.17, (0.34, 0.35, 0.38), METAL)
  body = figure([stick((0.42, 0, 0.80), (0.05, 0, 0.82), 0.17, 0.15), stick((0.0, 0, 0.76), (-0.72, 0, 0.88), 0.13, 0.08),
                 stick((0.10, 0, 0.42), (-0.15, 0, 0.45), 0.19), stick((0.74, 0, 0.34), (0.48, 0, 0.92), 0.05), stick((0.60, 0, 0.86), (0.66, 0, 0.92), 0.13)])
  add_solid(b, body, ((-0.95, 0.95), (-0.35, 0.35), (0.15, 1.15)), 0.024, 1800, (1, 1, 1), PAINT)
  b.box((-0.84, 0, 0.86), (0.04, 0.16, 0.07), (0.50, 0.02, 0.03), TAIL)
  b.disc((0.80, 0, 0.90), (1, 0, 0), 0.08, (0.80, 0.86, 0.92), HEAD)
  rider(b, (-0.22, 0.86), (0.46, 1.03), (0.02, 0.34))
  return b.build()


def bicycle():
  b = Builder()
  for x in (0.52, -0.50):
    hoop(b, x, 0.34, 0.022)
  frame = (0.55, 0.57, 0.62)
  for a, c in (((-0.50, 0.34), (-0.16, 0.86)), ((-0.50, 0.34), (-0.05, 0.30)), ((-0.05, 0.30), (-0.20, 0.92)), ((-0.05, 0.30), (0.36, 0.80)),
               ((-0.16, 0.80), (0.36, 0.84)), ((0.52, 0.34), (0.34, 0.98))):
    b.cylinder((a[0], 0, a[1]), (c[0], 0, c[1]), 0.022, frame, METAL, 8)
  b.cylinder((0.36, -0.28, 0.98), (0.36, 0.28, 0.98), 0.018, frame, METAL, 8)
  rider(b, (-0.22, 0.93), (0.36, 1.02), (0.0, 0.26))
  return b.build()


def wall():
  """Something solid close in front while parked. It says "stop here", not what it is."""
  b = Builder()
  add_box(b, (0.10, 0, 0.75), (0.20, 5.2, 1.5), 0.05, (0.40, 0.42, 0.46), METAL, 260, 0.04)
  for y in np.arange(-2.2, 2.3, 0.88):
    b.box((-0.012, y, 1.18), (0.02, 0.44, 0.16), (0.72, 0.46, 0.10), MATTE)
  return b.build()


def panel():
  """One meter of a wall or whatever else closes a way off, low enough to look over."""
  b = Builder()
  b.box((0, 0, 0.55), (0.14, 1.01, 1.10), (0.30, 0.33, 0.38), MATTE)
  b.box((0, 0, 1.12), (0.18, 1.01, 0.05), (0.62, 0.67, 0.74), MATTE)
  return b.build()


def text_plate(b, text, center, size, color, *, tracking=0.0, squeeze=1.0):
  """Flat lettering traced from a bold sans font, facing -x (toward the driver)."""
  import cv2
  import mapbox_earcut
  from PIL import Image, ImageDraw, ImageFont
  font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf", 480)
  widths = [font.getlength(ch) for ch in text]
  image = Image.new("L", (int(sum(widths) + tracking * 480 * (len(text) - 1)) + 40, 660), 0)
  draw, x = ImageDraw.Draw(image), 20.0
  for ch, w in zip(text, widths, strict=True):
    draw.text((x, 20), ch, 255, font=font)
    x += w + tracking * 480
  mask = np.asarray(image)
  rows, cols = np.nonzero(mask > 127)
  top, height, middle = rows.min(), rows.max() - rows.min() + 1, (cols.min() + cols.max()) / 2
  contours, tree = cv2.findContours((mask > 127).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
  scale = size / height
  for index, outline in enumerate(contours):
    if tree[0][index][3] >= 0:
      continue
    loops, child = [outline], tree[0][index][2]
    while child >= 0:
      loops.append(contours[child])
      child = tree[0][child][0]
    loops = [cv2.approxPolyDP(loop, 2.0, True)[:, 0].astype(np.float64) for loop in loops]
    flat = np.vstack(loops)
    triangles = mapbox_earcut.triangulate_float64(flat, np.cumsum([len(loop) for loop in loops]).astype(np.uint32)).reshape(-1, 3)
    points = np.column_stack([np.full(len(flat), center[0]), center[1] - (flat[:, 0] - middle) * scale * squeeze,
                              center[2] - (flat[:, 1] - top - height / 2) * scale])
    b.add(points, triangles, np.tile((-1.0, 0, 0), (len(points), 1)), color, MATTE)


def plate(b, outline, x, thickness, color, back=(0.45, 0.46, 0.48)):
  """A flat sign plate with the given (y, z) outline, facing -x."""
  outline = np.array(outline, float)
  count, middle = len(outline), outline.mean(0)
  for depth, normal, tint in ((x, -1.0, color), (x + thickness, 1.0, back)):
    points = np.column_stack([np.full(count + 1, depth), np.vstack([middle, outline])])
    b.add(points, [(0, 1 + i, 1 + (i + 1) % count) for i in range(count)], np.tile((normal, 0, 0), (count + 1, 1)), tint, MATTE)


def octagon(radius, z):
  return [(radius * np.cos(a), z + radius * np.sin(a)) for a in np.radians(22.5 + 45 * np.arange(8))]


def rounded(width, height, z, corner, steps=5):
  points = []
  for cy, cz, start in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
    for angle in np.radians(start + np.linspace(0, 90, steps)):
      points.append((cy * (width / 2 - corner) + corner * np.cos(angle), z + cz * (height / 2 - corner) + corner * np.sin(angle)))
  return points


def stop_sign():
  b = Builder()
  center = 2.45
  b.cylinder((0.03, 0, 0), (0.03, 0, center + 0.30), 0.032, (0.52, 0.53, 0.55), METAL, 14)
  plate(b, octagon(0.46, center), 0.0, 0.010, (0.95, 0.95, 0.95))
  plate(b, octagon(0.425, center), -0.004, 0.003, (0.72, 0.045, 0.06))
  text_plate(b, "STOP", (-0.008, 0, center), 0.27, (0.97, 0.97, 0.97), tracking=0.02, squeeze=0.80)
  return b.build()


def speed_sign():
  """A white rectangular limit sign; its number is drawn from the ``digit_*`` models."""
  b = Builder()
  center = 2.45
  b.cylinder((0.03, 0, 0), (0.03, 0, center + 0.45), 0.032, (0.52, 0.53, 0.55), METAL, 14)
  plate(b, rounded(0.80, 1.00, center, 0.06), 0.0, 0.010, (0.05, 0.05, 0.055))
  plate(b, rounded(0.765, 0.965, center, 0.045), -0.004, 0.003, (0.95, 0.95, 0.95))
  text_plate(b, "SPEED", (-0.008, 0, center + 0.345), 0.115, (0.05, 0.05, 0.055), tracking=0.05)
  text_plate(b, "LIMIT", (-0.008, 0, center + 0.175), 0.115, (0.05, 0.05, 0.055), tracking=0.05)
  return b.build()


def digit(value):
  b = Builder()
  text_plate(b, str(value), (-0.008, 0, 2.21), 0.36, (0.05, 0.05, 0.055), squeeze=0.95)
  return b.build()


def traffic_light(pole: bool):
  """Three-lamp signal head. The lamps use the tail (red), left (amber) and head (green) switches.

  The pole is long enough for the highest light; the shader hides what is below the ground."""
  b = Builder()
  case = (0.045, 0.047, 0.052)
  center = 0.0
  def shell(x, y, z):
    return smax(smax(np.abs(y) - 0.21, np.abs(z - center) - 0.60, 0.07), np.abs(x - 0.10) - 0.12, 0.03)
  points, triangles = surface(shell, ((-0.06, 0.26), (-0.25, 0.25), (-0.65, 0.65)), 0.016, 1100)
  b.add(points, triangles, gradient(shell, points), case, METAL)
  if pole:
    b.cylinder((0.12, 0, -4.6), (0.12, 0, -0.55), 0.045, (0.30, 0.31, 0.33), METAL, 14)
  plate(b, rounded(0.66, 1.48, 0.0, 0.10), 0.10, 0.012, (0.15, 0.155, 0.17), (0.05, 0.05, 0.055))
  for z, color, material in ((0.38, (0.24, 0.025, 0.03), TAIL), (0.0, (0.22, 0.12, 0.02), LEFT), (-0.38, (0.02, 0.17, 0.08), HEAD)):
    b.disc((-0.030, 0, z), (-1, 0, 0), 0.145, color, material, 36)
    # Visor: the upper part of a short tube.
    angles = np.radians(np.linspace(-20, 200, 22))
    ring = np.column_stack([np.zeros(22), np.cos(angles), np.sin(angles)])
    for radius, sign in ((0.162, 1), (0.152, -1)):
      points = np.vstack([ring * radius + (-0.02, 0, z), ring * radius + (-0.20, 0, z)])
      b.add(points, [t for i in range(21) for t in ((i, i + 1, 22 + i), (i + 1, 23 + i, 22 + i))], np.vstack([ring, ring]) * sign, case, METAL)
  return b.build()


def main():
  fine = "--draft" not in sys.argv
  step, scale = (0.0125, 1.0) if fine else (0.03, 0.4)
  models = {
    "own": build_car(liftback(), faces=int(11000 * scale), step=step, spoiler=True),
    "vehicle": build_car(crossover(), faces=int(7000 * scale), step=step),
    "van": build_car(van()[0], faces=int(5500 * scale), step=step, more=van()[1]),
    "pickup": build_car(pickup()[0], faces=int(6500 * scale), step=step, more=pickup()[1]),
    "truck": truck(), "bus": bus(), "motorcycle": motorcycle(), "bicycle": bicycle(), "person": person(), "wall": wall(), "panel": panel(),
    "stop_sign": stop_sign(), "speed_sign": speed_sign(), "traffic_light": traffic_light(True), "hanging_light": traffic_light(False),
    **{f"digit_{value}": digit(value) for value in range(10)},
  }
  for name, (shape, more) in (("vehicle", (crossover(), None)), ("van", van()), ("pickup", pickup())):
    models[name + "_far"] = build_car(shape, faces=900, step=0.035, more=more, far=True)
  arrays = {}
  for name, (vertices, triangles) in models.items():
    arrays[name + "_v"], arrays[name + "_i"] = np.frombuffer(vertices.tobytes(), np.uint8), triangles.reshape(-1)
    print(f"{name}: {len(vertices)} vertices, {len(triangles)} triangles")
  OUT.parent.mkdir(exist_ok=True)
  np.savez_compressed(OUT, **arrays)
  print(OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
  main()
