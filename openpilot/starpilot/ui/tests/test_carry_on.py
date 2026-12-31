"""The comma's screen stays on through an error in one picture, and comes back by itself when it is gone."""
import os
import signal
import time
from types import SimpleNamespace

import pytest

from openpilot.starpilot import trouble
from openpilot.starpilot.ui import carry_on, pulse
from openpilot.system.manager.process import PythonProcess


@pytest.fixture(autouse=True)
def kept(tmp_path, monkeypatch):
  monkeypatch.setattr(trouble, "starpilot_storage_root", lambda: tmp_path)
  monkeypatch.setattr(trouble, "note", lambda what, **facts: trouble.write(trouble.entry(what, **facts)))
  pulse._ends.value, pulse._beat.value = 0, 0.0
  return lambda: [line["what"] for line in trouble.lines()]


class Clock:
  now = 100.0

  def __call__(self):
    return self.now


def fail(carry):
  try:
    raise ValueError("no such lane")
  except ValueError as error:
    return carry.failed(error)


def test_holds_the_picture_then_a_plain_one_then_starts_anew(kept):
  clock = Clock()
  carry = carry_on.CarryOn(clock)
  assert not fail(carry)
  clock.now += carry_on.HOLD
  assert fail(carry)
  assert kept() == ["Screen: could not draw"]  # once, not sixty times a second
  clock.now += carry_on.GIVE_UP
  with pytest.raises(ValueError):
    fail(carry)


def test_an_error_now_and_then_neither_flickers_nor_starts_anew(kept):
  clock = Clock()
  carry = carry_on.CarryOn(clock)
  for _ in range(int(60 * carry_on.GIVE_UP)):
    assert not fail(carry)
    clock.now += 1 / 60
    carry.good()
    clock.now += 1 / 60
  assert kept() == ["Screen: could not draw"]


def test_good_pictures_forgive(kept):
  clock = Clock()
  carry = carry_on.CarryOn(clock)
  for _ in range(5):
    fail(carry)
    for _ in range(90):
      clock.now += 1 / 60
      carry.good()
  assert kept().count("Screen: drawing again") == 5


def test_a_display_that_takes_no_picture_is_set_up_again(kept):
  clock = Clock()
  carry = carry_on.CarryOn(clock)
  carry.heard("COMMA: Failed to page flip")
  carry.presented()
  carry.presented()  # the next one worked
  clock.now += 10
  with pytest.raises(RuntimeError):
    for _ in range(400):
      carry.heard("COMMA: Failed to rotate the frame: I/O error")
      carry.presented()
      clock.now += 1 / 60


def test_matrices_left_open_are_closed(monkeypatch):
  open_now = [0]
  fake = SimpleNamespace(rl_push_matrix=lambda: open_now.__setitem__(0, open_now[0] + 1),
                         rl_pop_matrix=lambda: open_now.__setitem__(0, open_now[0] - 1))
  for name in ("end_scissor_mode", "end_shader_mode", "end_blend_mode", "end_texture_mode"):
    setattr(fake, name, lambda: None)
  monkeypatch.setattr(carry_on, "rl", fake)
  monkeypatch.setattr(carry_on, "_depth", [0])
  carry_on.count_matrices()
  fake.rl_push_matrix()
  fake.rl_push_matrix()
  carry_on.tidy()
  carry_on.tidy()
  assert open_now == [0]


# The manager's end, with real processes

def dies(*_):
  pulse.beat()
  os._exit(3)


def hangs(*_):
  pulse.tell_where_it_hangs()
  pulse.beat()
  time.sleep(1000)


def lives(*_):
  while True:
    pulse.beat()
    time.sleep(.02)


def follow(process, seconds, until=lambda: False):
  watch, end = pulse.ScreenWatch(), time.monotonic() + seconds
  while time.monotonic() < end and not until():
    watch.update(process, True)
    if process.recover():
      process.start()
    time.sleep(.02)


@pytest.fixture
def process(monkeypatch):
  monkeypatch.setattr(pulse, "STARTING", .5)
  monkeypatch.setattr(pulse, "STUCK", .5)
  monkeypatch.setattr(pulse, "DYING", .3)
  made = PythonProcess("ui", "none", lambda *_: True, restart_on_exit=True, longest_pause=.2)
  yield made
  if made.proc is not None and made.proc.is_alive():
    made.proc.kill()
    made.proc.join()


def test_one_that_dies_is_started_again_soon_and_plainly_after_a_few(process, kept):
  process.launcher = dies
  process.start()
  follow(process, 10, until=lambda: pulse._ends.value >= pulse.OFTEN)
  assert pulse.often()
  first = trouble.lines()[0]
  assert first["what"] == "Screen went off" and first["code"] == 3 and first["driving"] and not first["hung"] and first["memory"]["free"] > 0
  process.launcher = lives
  follow(process, 1.5)
  assert process.proc.is_alive()


def test_one_that_hangs_says_where_and_is_replaced(process, kept):
  process.launcher = hangs
  process.start()
  pid = process.proc.pid
  follow(process, 10, until=lambda: "Screen went off" in kept())
  hung, off = trouble.lines()
  assert hung["what"] == "Screen hung" and any("hangs" in line for line in hung["stack"])
  assert off["hung"] and off["code"] == -signal.SIGKILL
  process.launcher = lives
  follow(process, 1.5)
  assert process.proc.is_alive() and process.proc.pid != pid


def test_one_that_is_stopped_on_purpose_is_left_alone(process, kept):
  process.launcher = lives
  process.start()
  follow(process, .3)
  process.shutting_down = True
  pulse.ScreenWatch(clock=lambda: time.monotonic() + 1000).update(process, True)
  assert kept() == [] and process.proc.is_alive()
