import math

import cv2
import numpy as np
import pytest

from pine_rear.lens import BOARD, HEIGHT, WIDTH, Check, Lens, Mount, Redraw, board_picture, camera
from pine_rear.saved import Saved

REAL = Lens(980.0, (968.0, 531.0), (-0.035, 0.012, -0.006, 0.001), True)  # bends differently than the usual one, and not in the middle


def photo(turn: np.ndarray, place: np.ndarray, size: float = 0.03) -> np.ndarray:
  """The chessboard as that lens shows it."""
  columns, rows = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
  angles = np.linspace(0, 1.45, 3000)
  right, down = columns - REAL.middle[0], rows - REAL.middle[1]
  out = np.maximum(np.hypot(right, down), 1e-9)
  angle = np.interp(out / REAL.focal, REAL._far(angles), angles)
  rays = np.stack((right / out * np.sin(angle), down / out * np.sin(angle), np.cos(angle)), axis=-1) @ turn
  eye = -turn.T @ place
  reach = -eye[2] / rays[..., 2]
  there = eye + rays * reach[..., None]
  u, v = there[..., 0] / size + 1, there[..., 1] / size + 1
  wide, tall = BOARD[0] + 1, BOARD[1] + 1
  paper = np.full(((tall + 2) * 64, (wide + 2) * 64), 235, np.uint8)
  r, c = np.indices((tall * 64, wide * 64)) // 64
  paper[64:-64, 64:-64] = np.where((r + c) % 2, 235, 25)
  shown = cv2.remap(paper, ((u + 1) * 64).astype(np.float32), ((v + 1) * 64).astype(np.float32), cv2.INTER_LINEAR, borderValue=110)
  shown = np.where((u > -1) & (u < wide + 1) & (v > -1) & (v < tall + 1) & (reach > 0), shown, 110).astype(np.uint8)
  return cv2.GaussianBlur(shown, (0, 0), 1.0)


def test_the_lens_check_finds_the_lens():
  random, check = np.random.default_rng(1), Check()
  for _ in range(60):
    turn, _ = cv2.Rodrigues(random.uniform(-0.6, 0.6, 3))
    far = random.uniform(0.18, 0.5)
    check.look(photo(turn, np.array((random.uniform(-0.9, 0.9) * far, random.uniform(-0.5, 0.5) * far, far)) - turn @ np.array((0.12, 0.075, 0.0))))
    if check.part >= 1:
      break
  assert check.part == 1 and check.reaches > 0.7
  found = check.measure()
  assert found.checked and found.error < 0.3
  for degrees in (0, 20, 40, 48):
    ray = np.array((math.sin(math.radians(degrees)), 0.0, math.cos(math.radians(degrees))))
    assert np.abs(found.seen_at(ray) - REAL.seen_at(ray)).max() < 3.0
  assert Lens.read(found.save()) == found


def test_too_little_is_no_lens():
  with pytest.raises(ValueError):
    Check().measure()
  assert not Check().look(np.zeros((HEIGHT, WIDTH, 3), np.uint8))


@pytest.mark.parametrize("lens", [Lens(), REAL])
def test_the_redrawn_picture_is_what_the_camera_says(lens):
  view, redraw = camera(lens, Mount(pitch=0.05, yaw=-0.03, roll=0.02)), Redraw(lens)
  picture = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
  points = ((8, 0, -1.05), (8, 5, -1.05), (5, -5, -1.05), (20, 2, 0.5))
  for point in points:
    u, v = lens.seen_at(view.rotation @ np.array(point, float))
    cv2.circle(picture, (round(u * 16), round(v * 16)), 96, (255, 255, 255), -1, cv2.LINE_AA, 4)
  y, uv = redraw(picture)
  assert y.shape == (HEIGHT, WIDTH) and uv.shape == (HEIGHT // 2, WIDTH // 2, 2)
  for ahead, left, up in points:
    u, v, _ = (float(value) for value in view.project(ahead, left, up + view.up))
    part = y[int(v) - 14:int(v) + 15, int(u) - 14:int(u) + 15].astype(float)
    down, right = np.indices(part.shape)
    assert abs((right * part).sum() / part.sum() - 14 + int(u) - u) < 0.6
    assert abs((down * part).sum() / part.sum() - 14 + int(v) - v) < 0.6


def test_the_board_on_the_screen_can_be_found():
  board = board_picture(1920, 1080)
  found, corners = cv2.findChessboardCornersSB(board, BOARD)
  assert found and len(corners) == BOARD[0] * BOARD[1]


@pytest.mark.parametrize("upside_down", [False, True])
@pytest.mark.parametrize("mirrored", [False, True])
def test_turning_the_picture_over(upside_down, mirrored):
  saved = Saved(lens=REAL)
  saved.turn_over(upside_down, mirrored)
  picture = np.array(((1, 2), (3, 4)), np.uint8)
  wanted = picture[::-1, ::-1] if upside_down else picture
  wanted = wanted[:, ::-1] if mirrored else wanted
  assert ((cv2.flip(picture, saved.flip) if saved.flip is not None else picture) == wanted).all()
  saved.turn_over(False, False)
  assert saved.lens.middle == pytest.approx(REAL.middle)


def test_settings_are_kept_and_nonsense_is_not(tmp_path):
  place = tmp_path / "settings.json"
  saved = Saved.read(place)
  saved.camera, saved.code, saved.lens, saved.mount, saved.aimed = "Cam", "ABCDEFGH", REAL, Mount(1.2, 2.5, 0.1, 0.1, 0.0, 0.01), True
  assert saved.write()
  assert Saved.read(place) == saved
  place.write_text('{"lens": {"focal": "nan", "middle": [1], "bends": []}, "mount": {"up": 99}, "aimed": 1, "camera": 7}')
  odd = Saved.read(place)
  assert odd.lens == Lens() and odd.mount == Mount() and not odd.aimed
  place.write_text("[")
  assert Saved.read(place).mount == Mount()
