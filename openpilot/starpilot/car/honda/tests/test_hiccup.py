"""The alarm about one late message, without anything that drives."""
import pytest

from openpilot.selfdrive.selfdrived.events import ET, Events, SoftDisableAlert
from openpilot.cereal import log
from openpilot.starpilot.car.honda import hiccup

Name = log.OnroadEvent.EventName


def alarms(*names):
  events = Events()
  for name in names:
    events.add(name)
  return events.create_alerts([ET.SOFT_DISABLE], [None, None, None, True, 300, None])


@pytest.fixture
def noted(monkeypatch):
  found = []
  monkeypatch.setattr(hiccup.trouble, 'note', lambda what, **facts: found.append(facts))
  return found


def run(bad, steers, ticks=600):
  """{tick: names}, and whether it steers by tick: in which ticks an alarm is let through."""
  calm = hiccup.Hiccup()
  return [tick for tick in range(ticks) if calm.calm(alarms(*bad.get(tick, ())), steers(tick), tick * .01)]


def test_what_it_waits_for_is_named_as_the_alarm_is():
  assert [alert.alert_type for alert in alarms(Name.commIssue, Name.commIssueAvgFreq, Name.selfdrivedLagging)] == list(hiccup.LATE)
  assert isinstance(alarms(Name.commIssue)[0], SoftDisableAlert)


@pytest.mark.parametrize('name', (Name.commIssue, Name.selfdrivedLagging))
def test_one_late_message_is_no_alarm_when_steering_goes_on(noted, name):
  assert run({100: (name,), 101: (name,)}, lambda tick: tick not in (100, 101, 102)) == []
  assert noted == [{'ms': 30, 'goes_on': True}]


def test_also_when_it_did_not_steer_before(noted):
  assert run({100: (Name.commIssue,)}, lambda tick: False) == []


def test_a_lasting_trouble_is_told_after_a_fifth_of_a_second(noted):
  assert run(dict.fromkeys(range(100, 200), (Name.commIssue,)), lambda tick: not 100 <= tick < 201) == list(range(120, 201))


def test_steering_that_does_not_come_back_is_told(noted):
  assert run({100: (Name.commIssue,)}, lambda tick: tick < 100) == [120]
  assert noted == [{'ms': 200, 'goes_on': False}]


def test_again_and_again_is_told_at_once(noted):
  assert run({tick: (Name.commIssue,) for tick in (100, 300, 500)}, lambda tick: tick % 100 != 0) == [500]


def test_every_other_alarm_is_told_at_once(noted):
  assert run({100: (Name.espDisabled,)}, lambda tick: tick != 100) == [100]
  assert run({100: (Name.espDisabled, Name.commIssue)}, lambda tick: tick != 100) == [100]
