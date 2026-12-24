"""Jetlink's big model takes over while the car is steered: only after a trial, and without a step in the steering."""
import math
import threading
import time
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from jetlink import protocol as P
from openpilot.cereal import log
from openpilot.starpilot.models import jetlink_steady as steady
from openpilot.starpilot.models.jetlink_steady import AGREE, FADE, FALLS, PATIENCE, PAUSE, RECENT, WARM, SteadyJoiningModelState

SPEED = 25.0


@pytest.fixture(autouse=True)
def no_machine_files(tmp_path, monkeypatch):
  from jetlink.comma import gadget
  monkeypatch.setattr(gadget, 'MODELD', tmp_path / 'modeld.json')
  monkeypatch.setattr(gadget, 'cc_orientation', lambda: None)
  monkeypatch.setattr(gadget, 'host_attached', lambda: True)


class Log:
  def __init__(self):
    self.lines = []

  def warning(self, message, *args):
    self.lines.append(message % args if args else message)

  error = info = exception = warning


def act(outputs, before, _lat, _long, speed):
  across, along = outputs['action']
  return log.ModelDataV2.Action(desiredCurvature=across / speed ** 2, desiredAcceleration=along, shouldStop=False)


class Small:
  chestnut = False
  lat_delay = 0.2

  def __init__(self):
    self.across, self.along, self.runs = 0.0, 0.0, 0

  def run(self, bufs, transforms, inputs, after_enqueue=None):
    self.runs += 1
    return {'action': (self.across, self.along)}

  get_action_from_model = staticmethod(act)


class Client:
  def __init__(self):
    self.dead, self.last_output, self.last_timings, self._in_flight = False, None, (0, 0, 20_000), []
    self.quiet, self.broken, self.t = False, False, NS()
    self.leave = Mock()

  @property
  def unanswered(self):
    return len(self._in_flight)

  def drain(self):
    if self.broken:
      self.dead = True
      raise P.LinkError("gone") if hasattr(P, 'LinkError') else OSError("gone")
    if not self.quiet and self._in_flight:
      self.last_output = self._in_flight[-1]
      self._in_flight.clear()

  def close(self):
    self.dead = True


class Big:
  """As much of a JetlinkModelState as the joining model touches."""
  chestnut = True
  behind = None
  held = False
  lat_delay = 0.0

  def __init__(self, client):
    self.client, self.warp = client, NS(made_by_small=True, output=b'', wait=lambda: None, start=Mock())
    self.across, self.along, self.raises = 0.0, 0.0, None
    self._need_reset, self._frame_id = True, 0
    self.resets, self.trips = [], None

  def prepare(self, bufs, transforms, inputs):
    self.warp.start()
    self.warp.wait()

  def send(self):
    self._frame_id += 1
    self.resets.append(self._need_reset)
    self._need_reset = False
    self.client._in_flight.append((self.across, self.along))

  def _outputs(self, output):
    return {'action': output}

  def run(self, bufs, transforms, inputs, after_enqueue=None):
    if self.raises is not None:
      raise self.raises
    return {'action': (self.across, self.along)}

  get_action_from_model = staticmethod(act)

  def close(self):
    self.client.close()


class Drive:
  def __init__(self, **kwargs):
    self.log, self.small, self.clients, self.bigs = Log(), Small(), [], []
    self.control, self.now, self.desire = True, 100.0, 0
    self.link = threading.Event()
    self.link.set()
    self.before = log.ModelDataV2.Action(desiredCurvature=0., desiredAcceleration=0., shouldStop=False)
    self.across: list[float] = []
    self.settings = {'across': 0.0, 'along': 0.0}
    self.model = SteadyJoiningModelState(self.small, self._connect, self._build, None, Mock(), progress=Mock(), log=self.log,
                                         in_control=lambda: self.control, clock=lambda: self.now, **kwargs)

  def _connect(self, should_stop=None):
    if not self.link.wait(5):
      raise TimeoutError
    self.clients.append(Client())
    return self.clients[-1], 'spec'

  def _build(self, client, spec):
    self.bigs.append(Big(client))
    self.bigs[-1].across, self.bigs[-1].along = self.settings['across'], self.settings['along']
    return self.bigs[-1]

  @property
  def big(self):
    return self.bigs[-1]

  def joined(self):
    end = time.monotonic() + 5
    while self.model._joined is None and time.monotonic() < end:
      time.sleep(0.002)
    assert self.model._joined is not None
    return self

  def frames(self, count, until=None):
    for number in range(count):
      desire = np.zeros(8, np.float32)
      desire[self.desire] = float(self.desire > 0)
      outputs = self.model.run({}, {}, {'desire_pulse': desire})
      action = self.model.get_action_from_model(outputs, self.before, .2, .3, SPEED)
      self.before = action
      self.across.append(action.desiredCurvature * SPEED ** 2)
      self.now += 0.05
      if until is not None and until():
        return number + 1
    return count

  def step(self):
    return max(abs(b - a) for a, b in zip(self.across[1:], self.across[2:], strict=False))


@pytest.fixture
def drive():
  drives = []

  def make(**kwargs):
    drives.append(Drive(**kwargs))
    return drives[-1].joined()
  yield make
  for made in drives:
    made.link.set()
    made.model.close()
    made.model._thread.join(5)


def test_takes_over_while_lane_keep_steers_without_a_step(drive):
  d = drive()
  d.settings['across'] = 0.3
  frames = d.frames(400, until=lambda: d.model.chestnut)
  assert WARM < frames < WARM + AGREE + 5
  assert d.small.runs == frames - 1  # it drove every frame until then
  assert d.model.big_model_state == 'running' and d.model.handovers == 1
  d.frames(2 * FADE)
  assert d.across[-1] == pytest.approx(0.3, abs=1e-3)
  assert d.step() < 0.3 / FADE + 1e-3
  assert not any(big.warp.start.called for big in d.bigs)  # the small model had made the picture already, and the trial's stand-in is gone
  assert not isinstance(d.big.warp, steady._Warped)


def test_with_nothing_in_control_it_takes_over_at_once(drive):
  d = drive()
  d.control = False
  d.frames(5)
  assert d.model.chestnut and d.model.handovers == 1


def test_control_let_go_during_the_trial_lets_it_take_over_at_once(drive):
  d = drive()
  d.settings['across'] = 0.9
  d.frames(20)
  assert not d.model.chestnut and d.model.big_model_state == 'ready'
  d.control = False
  d.frames(1)
  assert d.model.chestnut and d.across[-1] == pytest.approx(0.9)


def test_models_that_disagree_pause_and_try_again(drive):
  d = drive()
  d.settings['across'] = 1.0
  d.frames(WARM + PATIENCE + 5)
  assert not d.model.chestnut and d.model._resting is d.big and d.model.trial_note == "The two models disagree"
  sent = d.big._frame_id
  d.frames(int(PAUSE / 0.05) - 10)
  assert d.big._frame_id == sent  # the comma has a rest from it
  d.big.across = 0.1
  d.frames(WARM + AGREE + 20)
  assert d.model.chestnut and len(d.bigs) == 1
  assert d.big.resets.count(True) == 2  # its history started over
  assert not any(d.across[i] for i in range(10))


@pytest.mark.parametrize('what', ('lane change', 'curve'))
def test_waits_out_a_lane_change_and_a_hard_curve(drive, what):
  d = drive()
  if what == 'curve':
    d.small.across = d.settings['across'] = 2.2
  else:
    d.desire = 3
  d.frames(WARM + 40)
  assert not d.model.chestnut and d.model.trial_note == "Waiting for a calmer stretch"
  d.small.across = d.big.across = 0.2
  d.desire = 0
  d.frames(AGREE + 5)
  assert d.model.chestnut


def test_speed_only_counts_where_openpilot_does_the_speed(drive):
  d = drive(speed_control=lambda: False)
  d.settings['along'] = 1.5
  d.frames(WARM + AGREE + 5)
  assert d.model.chestnut
  other = drive(speed_control=lambda: True)
  other.settings['along'] = 1.5
  other.frames(WARM + AGREE + 5)
  assert not other.model.chestnut


def test_a_slow_big_model_never_drives(drive):
  d = drive()
  d.joined().clients[0].last_timings = (0, 0, 45_000)
  d.frames(RECENT + 3)
  assert not d.model.chestnut and d.small.runs == RECENT + 3 and d.model.trial_note == "Big model too slow"
  assert d.model.big_model_state == 'retrying'


def test_answers_that_stay_away_end_the_trial_soon(drive):
  d = drive()
  d.frames(5)
  d.big.client.quiet = True
  d.frames(5)
  assert d.model._trial is None and d.model.trial_note == "Big model too slow" and d.small.runs == 10


def test_a_link_that_dies_in_the_trial_costs_the_small_model_nothing(drive):
  d = drive()
  d.frames(10)
  d.link.clear()
  d.big.client.broken = True
  d.frames(10)
  assert d.small.runs == 20 and d.model.handovers == 0 and not d.model.chestnut
  assert d.model.trial_note == "Connection lost" and d.model.big_model_state == 'retrying'


def test_the_way_back_has_no_step_either(drive):
  d = drive()
  d.settings['across'] = 0.3
  d.frames(400, until=lambda: d.model.chestnut)
  d.frames(2 * FADE)
  d.link.clear()
  d.big.raises = OSError("cable")
  d.frames(2 * FADE)
  assert not d.model.chestnut and d.across[-1] == pytest.approx(0.0, abs=1e-6)
  assert d.step() < 0.3 / FADE + 1e-3


def test_a_bad_answer_is_nothing_to_start_from(drive):
  d = drive()
  d.settings['across'] = 0.3
  d.frames(400, until=lambda: d.model.chestnut)
  d.frames(2 * FADE)
  d.link.clear()
  d.big.raises = P.NotFinite("nan")
  d.frames(1)
  assert d.across[-1] == 0.0


def test_an_action_that_is_not_finite_ends_the_trial(drive):
  d = drive()
  d.settings['across'] = math.nan
  d.frames(WARM + 5)
  assert not d.model.chestnut and d.model.trial_note == "Big model gave a bad answer"


def test_many_hand_backs_end_the_trials_for_a_while(drive):
  d = drive()
  for _ in range(FALLS):
    d.frames(2000, until=lambda: d.model.chestnut)
    assert d.model.chestnut
    d.model._rejoin_at = 0
    d.big.raises = OSError("cable")
    d.frames(1)
    d.model._rejoin_at = 0  # no waiting in a test
    d.joined()
  d.frames(3000)
  assert not d.model.chestnut and d.model._trial is None
  d.control = False  # Jetlink's own rule is still there
  d.frames(2)
  assert d.model.chestnut


def test_a_trial_that_holds_up_the_driving_model_ends(drive):
  d = drive()
  d.frames(3)
  prepare = d.big.prepare

  def late(*args):
    d.now += 0.03
    prepare(*args)
  d.big.prepare = late
  d.frames(steady.STALLS + 1)
  assert d.model._trial is None
  assert d.model.handovers == steady.STALLS + 1  # modeld forgives the frames it cost


def test_the_record_says_why_the_small_model_drives(drive):
  d = drive()
  d.frames(3)
  assert d.model._runtime(1, {}, {}, False)['note'] == "Checking the big model"


def test_close_lets_go_of_a_model_on_trial():
  d = Drive().joined()
  d.frames(5)
  d.model.close()
  assert d.clients[0].dead and d.clients[0].leave.called
