from pathlib import Path
import time
from types import SimpleNamespace

import cv2
import pytest

from drive import KnowsAll, busy_road
from film import write
from pine_rear import words
from pine_rear.camera import Known, Recording, likely
from pine_rear.detector import Patience, Yolo
from pine_rear.engine import Engine, Motion, Status
from pine_rear.graphics import Card
from pine_rear.link import State
from pine_rear.saved import Saved


def test_which_camera():
  built_in, rear = Known("Integrated Camera", 0, 700), Known("Innomaker-U20CAM-PS5268", 1, 700)
  assert likely([built_in, rear]) is rear and likely([rear, built_in]) is rear
  assert likely([built_in, rear], "Integrated Camera") is built_in
  assert likely([built_in, Known("USB Camera", 1, 700)]).name == "USB Camera"
  assert likely([]) is None


def test_motion_between_two_pictures():
  motion = Motion()
  assert motion.between(1.0, 1.1) == (0.0, 0.0)
  for step in range(20):
    motion.add(step * 0.05, 10.0 + step, 0.1)
  motion.add(2.0, float("nan"), 0.0)
  speed, turn = motion.between(0.5, 0.53)
  assert 19 < speed < 22 and turn == pytest.approx(0.1)
  assert motion.between(1.2, 1.25)[0] == 29.0  # the last word holds for a moment
  assert motion.between(5.0, 5.1) == (0.0, 0.0)


def test_every_state_has_words():
  for what in ("apart", "connected", "looking", "code", "busy", "version", "lost", "odd"):
    how, word, _ = words.comma(State(what, "cable", "why"))
    assert how in (words.GOOD, words.WAITING, words.BAD) and word
  for what in ("running", "small", "opening", "looking", "gone", "ended"):
    assert words.camera(Status(camera=what), 30.0)[1]
  for name in ("starting", "off", "graphics card"):
    assert words.detector(Status(detector=name))[1]
  for aimed in (False, True):
    for moving in (False, True):
      assert words.aim(Status(), aimed, moving, True, True)[1]


def test_patience_when_the_driving_model_gets_slower():
  now = [0.0]
  patience = Patience(lambda: now[0])
  assert patience.wait() == 0.0
  for _ in range(400):
    now[0] += 0.05
    patience.model({"ms": 30.0, "drop": 0.0, "big": False})
  assert not patience.resting


class Runtime:
  """onnxruntime on a computer with these cards, each with its speed in seconds for the largest picture."""
  ExecutionMode = SimpleNamespace(ORT_SEQUENTIAL=0)

  def __init__(self, speeds: dict[int, float], broken=()):
    self.speeds, self.broken, self.tried = speeds, broken, []

  def get_available_providers(self):
    return ["DmlExecutionProvider", "CPUExecutionProvider"]

  def SessionOptions(self):
    return SimpleNamespace(add_free_dimension_override_by_name=lambda *_: None)

  def InferenceSession(self, path, options, providers):
    (provider, chosen), = providers
    if chosen.get("device_id") in self.broken:
      raise RuntimeError("no memory")
    self.tried.append(chosen.get("device_id"))
    return SimpleNamespace(get_providers=lambda: [provider], get_inputs=lambda: [SimpleNamespace(name="in")])


@pytest.mark.parametrize(("speeds", "broken", "number", "shape"), [
  ({0: 0.100, 1: 0.010}, (), 1, (640, 1280)),  # the processor's own is too slow: Jetlink's card has time for it
  ({0: 0.045, 1: 0.010}, (), 0, (480, 960)),  # fast enough for the middle size, and Jetlink is left alone
  ({1: 0.060}, (), 1, (320, 800)),  # one card, a slow one
  ({0: 0.045, 1: 0.010}, (0,), 1, (640, 1280)),
  ({0: 0.045, 1: 0.010}, (0, 1), None, (320, 800)),  # the processor
  ({}, (), None, (320, 800))])
def test_which_graphics_card(monkeypatch, speeds, broken, number, shape):
  runtime = Runtime(speeds, broken)

  def attempt(self, runtime, place, shape):
    session = runtime.InferenceSession("", None, [(place.provider, place.options)])
    largest = speeds.get(place.options.get("device_id"), 0.9)
    return session, largest * shape[0] * shape[1] / (640 * 1280)
  monkeypatch.setattr(Yolo, "_try", attempt)
  known = tuple(Card(one, f"card {one}", one << 30) for one in speeds)
  found = Yolo(Path("network"), runtime=runtime, known=known)
  assert found.shape == shape and found.name.startswith("processor" if number is None else f"card {number}")
  assert bool(found.trouble) == bool(broken)
  assert found.took == pytest.approx(speeds.get(number, 0.9) * shape[0] * shape[1] / (640 * 1280))


def test_a_recording_is_played_as_it_was(tmp_path):
  film, target = busy_road(1.0), tmp_path / "film.mp4"
  write(target, film)
  recording = Recording(target)
  times = []
  while not recording.done:
    if (found := recording.newest()) is not None:
      times.append(found[1])
  assert len(times) == len(film.times)
  assert times[-1] - times[0] == pytest.approx(film.times[-1], abs=0.01)


def test_recording_and_playing_it_again(tmp_path, monkeypatch):
  from pine_rear import engine as engines
  monkeypatch.setattr(engines, "recordings", lambda: tmp_path)
  film = busy_road(1.5)
  source = tmp_path / "source.mp4"
  write(source, film)
  engine = Engine(Saved(place=tmp_path / "settings.json"), video=source, detector=lambda: KnowsAll(film.scene), faces=lambda: None)
  assert engine._make_link(None) is None  # a recording never gets to the comma
  engine.record(True)
  engine._heard({"v": 12.0, "w": 0.0}, time.monotonic())
  engine.start()
  until = time.monotonic() + 20
  while engine.status.camera != "ended" and time.monotonic() < until:
    time.sleep(0.05)
  path = engine._recorder.path
  trouble = engine.status.trouble
  engine.close()
  assert trouble == "" and path.exists()
  video = cv2.VideoCapture(str(path))
  assert video.get(cv2.CAP_PROP_FRAME_COUNT) >= len(film.times) * 0.7
  again = Recording(path, hurry=True)
  assert again.newest() is not None
  assert [message["v"] for _, message in again.said(time.monotonic() + 1)] == [12.0]


def test_the_window_shows_a_drive(tmp_path):
  widgets = pytest.importorskip("PySide6.QtWidgets")
  from pine_rear import window
  app = widgets.QApplication.instance() or widgets.QApplication([])
  film, source = busy_road(2.0), tmp_path / "film.mp4"
  write(source, film)
  engine = Engine(Saved(place=tmp_path / "settings.json"), video=source, detector=lambda: KnowsAll(film.scene), faces=lambda: None)
  shown = window.Window(engine, tray=False)
  shown.show()
  engine.start()
  until = time.monotonic() + 1.5
  while time.monotonic() < until:
    app.processEvents()
    time.sleep(0.02)
  assert shown.picture.view.y is not None
  picture = shown.grab().toImage()
  assert picture.width() > 800
  settings = window.Settings(engine, shown)
  settings.back.setValue(100.0)
  settings.measured.setChecked(True)
  settings.up.setValue(40.0)
  settings.code.setText("abcd-efgh")
  settings.accept()
  assert engine.saved.mount.back == pytest.approx(2.54) and engine.saved.mount.up == pytest.approx(1.016) and engine.saved.height_known
  assert Saved.read(tmp_path / "settings.json").code == "abcd-efgh"
  check = window.LensCheck(engine, shown)
  check.resize(1200, 800)
  check.show()
  app.processEvents()
  assert not check.grab().isNull()
  check.done(0)
  shown.close()
  engine.close()
