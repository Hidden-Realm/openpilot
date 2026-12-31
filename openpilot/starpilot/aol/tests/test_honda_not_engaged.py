"""A press of the manual Integra's buttons either does what it should or the screen says why not."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from openpilot.cereal import log
from openpilot.selfdrive.selfdrived.selfdrived import SelfdriveD
from openpilot.starpilot.aol.tests import test_honda_integra_manual_caller as caller
from openpilot.system.manager.process_health import driving_process_failures

Name = log.OnroadEvent.EventName


class ReactingCruise:
  """The car's own cruise: set turns it on when it is let go; cancel turns it off, also when openpilot presses it."""
  on = False  # its lane keep, which this is not about

  def __init__(self):
    self.cruise, self.held, self.cancelled = False, False, 0

  def see(self, _tick, buttons):
    if any(cruise == 2 for cruise, _ in buttons):
      self.cancelled += self.cruise
      self.cruise = False

  def frame(self, main, button):
    if self.held and button == 0 and main:
      self.cruise = True
    self.held = button == 3
    self.cruise &= bool(main) and button != 2
    return {'main': int(main), 'button': button, 'cruise': int(self.cruise)}


class TestNotEngaged(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.enterClassContext(caller.honda_native_pair())

  def drive(self, name=None, start=0, end=0, ticks=760, *, stays_off=False):
    """On at 40, set at 100, off at 250 and on again at 350, set again at 600."""
    car, count, original = ReactingCruise(), [0], SelfdriveD.update_events

    def update_events(selfdrived, CS):
      original(selfdrived, CS)
      count[0] += 1
      if name is not None and start < count[0] < end:
        selfdrived.events.add(name)

    def script(tick):
      pressed = 3 if 100 <= tick < 112 or 600 <= tick < 612 else 1 if 245 <= tick < 257 or 345 <= tick < 357 else 0
      return car.frame(40 <= tick < 250 or tick >= 350 and not stays_off, pressed)
    run = caller.TestManualIntegraCaller('test_stock_cruise')
    run.factory_lane_keep = car
    self.kept = []
    with (patch.object(SelfdriveD, 'update_events', update_events),
          patch('openpilot.starpilot.trouble.note', side_effect=lambda what, **facts: self.kept.append((what, facts)))):
      rows = run.drive(script=script, ticks=ticks)
    return rows, car, [(row.alert, row.alert_detail) for row in rows]

  def test_off_and_on_again(self):
    rows, car, told = self.drive()
    self.assertTrue(rows[240].enabled and rows[240].lat)
    self.assertFalse(rows[300].enabled or rows[300].lat)
    self.assertTrue(rows[400].lat and rows[700].enabled and rows[700].lat)
    self.assertIn(('Cruise Off', 'You have control'), told)  # and no alarm for the driver's own press
    self.assertFalse(any(title in ('Lane Keep Is Off', 'Cruise Did Not Start', 'TAKE CONTROL IMMEDIATELY') for title, _ in told))
    self.assertEqual(car.cancelled, 0)
    self.assertEqual(self.kept, [])

  def test_a_car_that_does_not_answer_is_named(self):
    rows, _, told = self.drive(stays_off=True, ticks=500)
    self.assertFalse(any(row.main for row in rows[260:]))
    self.assertFalse(any(title == 'Cruise Is Still Off' for title, _ in told[:357]))  # nor for the press that turned it off
    self.assertIn(('Cruise Is Still Off', 'The car did not turn it on. Press it again'), told[425:480])
    (what, facts), = self.kept
    self.assertEqual(what, 'Cruise Is Still Off')
    self.assertEqual(facts['panda'][0]['faults'], ['interruptRateCan2'])
    self.assertTrue(any('main off' in step for step in facts['before']) and 'mainCruise' in facts['before'][-1])
    self.assertNotIn('state', facts)
    json.dumps(facts)

  def test_a_block_that_stays_is_named(self):
    rows, car, told = self.drive(Name.bigModelLoading, 300, 9999)
    self.assertFalse(any(row.lat or row.enabled for row in rows[360:]))
    self.assertIn(('Lane Keep Is Off', 'Big Model Loading'), told[430:560])
    kept = [what for what, _ in self.kept]
    self.assertEqual(kept, ['Lane keep let go', 'Lane Keep Is Off', 'Cruise Did Not Start'])
    self.assertIn('bigModelLoading', self.kept[1][1]['events'])
    self.assertIn(('Cruise Did Not Start', 'Big Model Loading'), told[700:])
    self.assertEqual(car.cancelled, 1)

  def test_what_only_ends_steering_is_named_too(self):
    _, _, told = self.drive(Name.bigModelFailed, 300, 9999, ticks=500)
    self.assertIn(('Lane Keep Is Off', 'Big Model Failed'), told[430:])

  def test_a_press_lost_in_a_short_block_asks_for_another(self):
    rows, _, told = self.drive(Name.bigModelLoading, 300, 420)
    self.assertFalse(rows[590].lat)
    self.assertIn(('Lane Keep Is Off', 'Turn cruise off and on again'), told[430:590])
    self.assertTrue(rows[700].enabled and rows[700].lat)
    self.assertNotIn(told[700][0], ('Lane Keep Is Off', 'Cruise Did Not Start'))


def test_only_driving_processes_hold_up_driving():
  def process(name, running=False):
    return SimpleNamespace(name=name, shouldBeRunning=True, running=running)
  assert driving_process_failures([process(name) for name in ('drive_server', 'spotifyd', 'navtilesd', 'galaxy_phone')]) == set()
  assert driving_process_failures([process('controlsd'), process('spotifyd'), process('card', True)]) == {'controlsd'}
