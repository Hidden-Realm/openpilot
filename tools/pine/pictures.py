#!/usr/bin/env python3
"""Draws the pictures of docs/pine with PINE's own renderer, from roads and traffic made up here. Nothing recorded is used.

xvfb-run -a python3 tools/pine/pictures.py [names]     # on a computer with OpenGL ES (Mesa is enough)
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for folder in (ROOT, ROOT / "opendbc_repo", ROOT / "msgq_repo"):
  sys.path.insert(0, str(folder))

from openpilot.starpilot.pine.renderer import Renderer
from openpilot.starpilot.pine.scene import LEFT_DASHED, RIGHT_DASHED
from openpilot.starpilot.pine.sense.roadmap import RoadMap, View
from openpilot.starpilot.pine.tests import test_map as town_kit
from openpilot.starpilot.pine.tests.test_view import model
from openpilot.starpilot.pine.world import World
from openpilot.starpilot.ui.raylib import rl

OUT = ROOT / "docs" / "pine"
SIZE = 1280, 720
PRIMARY, SECONDARY, STREET, RAMP = (town_kit.CLASSES.index(name) for name in ("primary", "secondary", "street", "motorway"))

# A made-up town: a divided road with three lanes each way that gets a fourth, a wide cross street, a side street.
CROSS = 74
TOWN = town_kit.town(
  (PRIMARY, True, "1", [(-900, 0), (900, 0)]),
  (PRIMARY, True, "1", [(900, 17), (-900, 17)]),
  (SECONDARY, False, "Oak St", [(CROSS, -400), (CROSS, 400)]),
  (STREET, False, "Elm St", [(150, -300), (150, 0)]),
  signals=[(CROSS - 12, 6), (CROSS + 12, 19)],
)
COUNTS = town_kit.counts(
  (PRIMARY, True, 3, (-900, 0), (CROSS, 0)),
  (PRIMARY, True, 4, (CROSS, 0), (900, 0)),
  (PRIMARY, True, 3, (900, 17), (-900, 17)),
  (SECONDARY, False, 5, (CROSS, -400), (CROSS, 400)),
)


def thing(number, kind, x, y, yaw=0.0, speed=0.0, lamp="", z=0.0):
  return {
    "id": number,
    "kind": kind,
    "x": x,
    "y": y,
    "yaw": yaw,
    "z": z,
    "vx": speed * math.cos(yaw),
    "vy": speed * math.sin(yaw),
    "lamp": lamp,
    "scale": 1.0,
    "moving": abs(speed) > 0.5,
  }


def lines():
  """Our lane between dashed lines, a solid one at the shoulder."""
  dashed = LEFT_DASHED | RIGHT_DASHED
  return [[0, 0.0, 0, 0.0, 0.0], [1, 0.0, dashed, 12.2, 3.0], [2, 0.0, dashed, 12.2, 3.0], [3, 0.0, 0, 0.0, 0.0]]


class Town:
  """The map as the camera reader would report it along the way."""

  def __init__(self, place: float):
    self.found = RoadMap(lambda key: TOWN if key == town_kit.KEY else None, None, lambda *_: COUNTS)
    self.x, self.steps = place - 60.0, 0
    for _ in range(100):
      self.go(12.0)

  def go(self, speed: float) -> None:
    scale, (ax, ay) = town_kit.meters_per_tile(town_kit.HERE[0]), town_kit.world_xy(*town_kit.HERE)
    self.x, self.steps = self.x + speed * 0.05, self.steps + 1
    self.found.move(speed, 0.0, 0.05)
    if self.steps % 2 == 0:
      self.found.fix(self.steps + 1, *town_kit.lat_lon(ax + self.x / scale, ay), 90.0)
    if self.steps % 4 == 0:
      along = np.arange(0.0, 90.0, 5.0)
      self.found.update(View(None, (6.6, -6.6), 0.0, along, 0 * along, True, 3), 0.2)


SCENES = {
  # name: (speed, where on the road, things, lead, view, stop, map)
  "road": (
    13.0,
    0.0,
    [
      thing(1, "car", 21, 3.7, 0, 13),
      thing(2, "pickup", 44, -3.6, 0, 12),
      thing(3, "car", 30, 13.4, math.pi, 13),
      thing(4, "truck", 60, 17.0, math.pi, 12),
      thing(5, "car", 12, 17.0, math.pi, 14),
      thing(6, "light", CROSS + 12, 2.0, z=5.2, lamp="green"),
      thing(7, "light", CROSS + 12, -2.0, z=5.2, lamp="green"),
    ],
    (33.0, 0.0, 13.0, 0.0),
    None,
    None,
    True,
  ),
  "junction": (
    0.0,
    CROSS - 22.0,
    [
      thing(1, "car", 4, 3.7),
      thing(2, "car", 24, -9, math.pi / 2, 7),
      thing(3, "bus", 19.5, 24, -math.pi / 2, 6),
      thing(4, "person", 11.5, -9.5, math.pi / 2, 1),
      thing(5, "light", 34, 2.0, z=5.2, lamp="red"),
      thing(6, "light", 34, -2.0, z=5.2, lamp="red"),
      thing(7, "van", 40, 13.4, math.pi),
    ],
    None,
    (0.55, 0.62, 30.0),
    8.0,
    True,
  ),
  "above": (
    13.0,
    0.0,
    [thing(1, "car", 12, 3.7, 0, 13), thing(2, "pickup", 30, -3.6, 0, 12), thing(3, "car", 24, 13.4, math.pi, 13), thing(4, "bus", 2, 17.0, math.pi, 12)],
    (20.0, 0.0, 13.0, 0.0),
    (0.0, math.radians(68), 38.0),
    None,
    True,
  ),
  "cameras_only": (13.0, 0.0, None, (33.0, 0.0, 13.0, 0.0), None, None, False),
}
SCENES["cameras_only"] = (*SCENES["road"][:2], SCENES["road"][2], *SCENES["road"][3:6], False)


class Screen:
  def __init__(self):
    rl.set_config_flags(rl.ConfigFlags.FLAG_WINDOW_HIDDEN)
    rl.init_window(64, 64, "PINE")
    self.target = rl.load_render_texture(*SIZE)
    self.gl = ctypes.CDLL("libGLESv2.so.2")
    self.gl.glBindFramebuffer.argtypes = [ctypes.c_uint] * 2
    self.gl.glReadPixels.argtypes = [ctypes.c_int] * 4 + [ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p]

  def picture(self, scene) -> np.ndarray:
    width, height = SIZE
    renderer = Renderer(*SIZE)  # one for each world, as on the car screen
    texture = renderer.draw(scene)
    rl.begin_texture_mode(self.target)
    rl.clear_background(rl.BLACK)
    rl.draw_texture_pro(
      rl.Texture(texture, width, height, 1, 7), rl.Rectangle(0, 0, width, -height), rl.Rectangle(0, 0, width, height), rl.Vector2(0, 0), 0.0, rl.WHITE
    )
    rl.end_texture_mode()
    pixels = np.zeros((height, width, 4), np.uint8)
    self.gl.glBindFramebuffer(0x8D40, self.target.id)
    self.gl.glReadPixels(0, 0, width, height, 0x1908, 0x1401, pixels.ctypes.data)
    self.gl.glBindFramebuffer(0x8D40, 0)
    return pixels[::-1, :, [2, 1, 0]].copy()


def scene(name: str):
  speed, place, things, lead, view, stop, mapped = SCENES[name]
  world = World()
  if view is not None:
    world.orbit.next_view()
    world.orbit._goal, world.orbit.moved = list(view), True
  town = Town(place - 5.0 * speed) if mapped else None
  driving = model(speed=max(speed, 5.0), stop=stop, seen=(0.9, 0.95, 0.95, 0.9))
  driving.roadEdges[0].y, driving.roadEdges[1].y = [-6.6] * 33, [6.6] * 33  # three lanes, us in the middle
  drawn = None
  for step in range(100):
    if town is not None:
      town.go(speed)
    report = {"things": things, "lines": lines()} if step % 4 == 0 else None
    if report is not None and town is not None:
      report["map"] = town.found.report()
    drawn = world.update(0.05, speed=speed, model=driving, active=True, lead=lead, **({"sense": report, "sense_age": 0.0} if report else {}))
  return drawn


def main() -> None:
  OUT.mkdir(parents=True, exist_ok=True)
  screen = Screen()
  for name in sys.argv[1:] or SCENES:
    cv2.imwrite(str(OUT / f"{name}.png"), screen.picture(scene(name)), [cv2.IMWRITE_PNG_COMPRESSION, 9])
    print(f"docs/pine/{name}.png")


if __name__ == "__main__":
  main()
