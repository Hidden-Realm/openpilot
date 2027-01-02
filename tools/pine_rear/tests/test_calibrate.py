import math

import numpy as np

from pine_rear.calibrate import SURE, Calibrator
from pine_rear.lens import Mount, Redraw
from scene import Other, Road, Scene


def drive(calibrator: Calibrator, scene: Scene, looks: int, start: float = 0.0, turn: float = 0.0) -> None:
  redraw = Redraw(scene.lens)
  for look in range(looks):
    for later in (0.0, 1 / 30):
      time = start + look * 0.33 + later
      y, _ = redraw(scene.picture(time))
      calibrator.see(y, time, scene.speed, turn, [(one.left, one.top, one.right, one.bottom) for one in scene.boxes(time)])


def test_it_finds_how_the_camera_is_mounted():
  true = Mount(up=1.17, pitch=0.20, yaw=-0.06, roll=0.03)
  scene = Scene(Road(), [Other(-15, 0, 14.2), Other(-30, 1, 17.0)], mount=true, speed=14.0, coarse=True)
  calibrator = Calibrator(scene.lens, Mount())
  drive(calibrator, scene, SURE + 40)
  found = calibrator.mount
  assert abs(found.pitch - true.pitch) < math.radians(0.3) and abs(found.yaw - true.yaw) < math.radians(0.4)
  assert abs(found.up - true.up) < 0.06 and abs(found.roll - true.roll) < math.radians(0.8)


def test_it_learns_nothing_while_standing_or_turning():
  scene = Scene(Road(), [], speed=14.0, coarse=True)
  calibrator = Calibrator(scene.lens, Mount())
  y = np.zeros((1080, 1920), np.uint8)
  for look in range(50):
    assert calibrator.see(y, look * 0.05, 0.0, 0.0) is None
    assert calibrator.see(y, look * 0.05, 20.0, 0.3) is None
  assert calibrator.found.aims == 0 and calibrator.mount == Mount()


def test_a_dark_picture_says_nothing():
  calibrator = Calibrator(Scene(Road(), []).lens, Mount())
  y = np.zeros((1080, 1920), np.uint8)
  for look in range(200):
    calibrator.see(y, look / 30, 20.0, 0.0)
  assert calibrator.found.aims == 0
