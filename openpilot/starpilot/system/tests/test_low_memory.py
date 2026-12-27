from openpilot.starpilot.system.memory import LowMemory, give_back, used_here
from openpilot.starpilot.ui.put_away import GONE, PutAway


def run(low, *steps):
  """(seconds, percent) after each other; when it came on."""
  now, found = getattr(run, "now", 0.0), []
  for seconds, percent in steps:
    for _ in range(int(seconds * 10)):
      now += 0.1
      low.update(percent, now)
    found.append(low.on)
  run.now = now
  return found


def test_a_full_comma_that_stays_as_it_is_says_nothing():
  assert run(LowMemory(), (300, 88), (600, 92), (600, 94)) == [False, False, False]


def test_it_comes_on_when_nearly_nothing_is_left_or_soon_will_be_and_off_well_below():
  assert run(LowMemory(), (90, 92), (1, 97), (5, 92), (5, 95), (60, 92), (1, 90)) == [False, False, False, True, True, False]
  assert run(LowMemory(), (90, 85), (2, 93), (2, 93.5)) == [False, False, True]  # eight more within a minute
  assert run(LowMemory(), (5, 0), (5, 94)) == [False, False]  # nothing was known before


def test_a_tap_puts_the_warning_away_until_it_was_gone():
  now = [100.0]
  screen = PutAway(lambda: now[0])
  screen.tap()  # nothing shows
  assert not screen.hides("lowMemory/permanent")
  screen.tap()
  assert screen.hides("lowMemory/permanent")
  assert not screen.hides("lowMemory/softDisable") and not screen.hides("steerSaturated/warning")
  now[0] += GONE - 1
  assert screen.hides("lowMemory/permanent")
  now[0] += GONE + 1
  assert not screen.hides("lowMemory/permanent")


def test_memory_is_given_back():
  held = [bytes(1000) for _ in range(60_000)]
  before = used_here()
  del held
  give_back()
  assert 0 < used_here() < before - 30
