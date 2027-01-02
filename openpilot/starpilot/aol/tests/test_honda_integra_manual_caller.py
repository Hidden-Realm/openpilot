"""Hand-selected 6MT Integra through the real Card, SelfdriveD, Controls, pandad negotiation and panda safety.

Uses what the car's own drive log shows: no gearbox or ENGINE_DATA message, no firmware match, and the panda's
CAN2 interrupt-rate diagnostic present from startup.
"""
import os
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from opendbc.can.packer import CANPacker
from opendbc.can.parser import CANParser
from opendbc.car import Bus, car_helpers, gen_empty_fingerprint, structs
from opendbc.car.honda.hud_objects import create_hud_object
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.lane_path import MUX_CYCLE
from opendbc.car.honda.values import CAR, DBC
from opendbc.safety.tests.libsafety import libsafety_py
from openpilot.cereal import log, messaging
from openpilot.common.params import Params
from openpilot.common.prefix import OpenpilotPrefix
from openpilot.selfdrive.car.card import Car
from openpilot.selfdrive.controls.controlsd import Controls
from openpilot.selfdrive.selfdrived.selfdrived import SelfdriveD
from openpilot.starpilot.aol.tests.honda_native_fixture import honda_native_pair
from openpilot.starpilot.aol.tests.honda_pandad_order import PandadOrder
from openpilot.starpilot.aol.tests.honda_selfdrive_step import selfdrive_step
from openpilot.starpilot.car.honda.cluster import DEFAULT_ON_MARKER, default_on
from openpilot.starpilot.lateral.tests.test_lane_runtime import feed
from openpilot.starpilot.storage import starpilot_storage_root

DIAGNOSTIC = 1 << 3
LANE_PATH, HUD_OBJECTS, LKAS_HUD_2 = 0x6CD5554, 0x6CD5557, 0xF31AA54


def camera_objects(packer, tick):
  """The factory camera's vehicle list: one car beside us in slot 3, everything else empty."""
  if tick % 2:
    return []
  mux = MUX_CYCLE[(tick // 2) % len(MUX_CYCLE)]
  beside = {'d_rel': 12., 'y_rel': 3.4, 'object_id': 9, 'is_lead_car': 0, 'car_type': 7, 'rotation': 0}
  return [create_hud_object(packer, 2, mux, beside if (mux - 1) % 16 == 3 else None)]


def road(now):
  event = messaging.new_message('modelV2', valid=True, logMonoTime=now)
  model = event.modelV2
  model.init('laneLines', 4)
  for line, y in zip(model.laneLines, (-5.2, -1.7, 1.7, 5.2), strict=True):
    line.x, line.y = [float(x) for x in np.linspace(0., 190., 33)], [y] * 33
  model.laneLineProbs = [.9] * 4
  model.init('leadsV3', 1)
  lead = model.leadsV3[0]
  lead.prob, lead.x, lead.y, lead.v = .9, [40.], [0.], [20.]
  return event.as_reader()


class FactoryLaneKeep:
  """The camera's own lane keep: each press of the LKAS button toggles it."""
  def __init__(self, on=True, deaf=False, flaky=False):
    self.on, self.deaf, self.flaky, self.presses, self.last = on, deaf, flaky, 0, -100

  def see(self, tick, buttons):
    if (0, 1) not in buttons:
      return
    if tick - self.last > 10:
      self.presses += 1
      # Flaky: misses the first press, takes the second as two
      if not self.deaf and not (self.flaky and self.presses < 3):
        self.on = not self.on
    self.last = tick


class TestManualIntegraCaller(unittest.TestCase):
  factory_lane_keep = None
  first_start = False

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.enterClassContext(honda_native_pair())

  def make_car(self, alpha, cluster=False):
    saved = Params()
    for name, value in (('OpenpilotEnabledToggle', True), ('AlphaLongitudinalEnabled', alpha), ('AlwaysOnLateral', True),
                        ('SafeMode', False), ('IsOffroad', False), ('ControlsReady', False), ('IsReleaseBranch', False),
                        ('HondaCivicCluster', cluster and not self.first_start)):
      saved.put_bool(name, value, block=True)
    marker = starpilot_storage_root() / DEFAULT_ON_MARKER
    marker.unlink(missing_ok=True)
    if not self.first_start:
      marker.parent.mkdir(parents=True, exist_ok=True)
      marker.touch()
    for name, value in (('LKASButtonControl', 0), ('MainCruiseButtonControl', 0), ('PauseAOLOnBrake', 0.0)):
      saved.put(name, value, block=True)
    fingerprint = gen_empty_fingerprint()
    fingerprint[2].update(dict.fromkeys((LANE_PATH, HUD_OBJECTS, LKAS_HUD_2), 8))
    with ExitStack() as io:
      io.enter_context(patch('openpilot.selfdrive.car.card.messaging.recv_one_retry', return_value=SimpleNamespace(can=[1])))
      io.enter_context(patch('openpilot.selfdrive.car.card.can_comm_callbacks', return_value=(lambda *a, **kw: [], lambda *a, **kw: None)))
      io.enter_context(patch('openpilot.selfdrive.car.card.obd_callback', return_value=lambda _: None))
      io.enter_context(patch.object(car_helpers, 'get_vin', return_value=(-1, -1, '0' * 17)))
      io.enter_context(patch.object(car_helpers, 'get_present_ecus', return_value=set()))
      io.enter_context(patch.object(car_helpers, 'get_fw_versions_ordered', return_value=[]))
      io.enter_context(patch.object(car_helpers, 'can_fingerprint', return_value=(None, fingerprint)))
      return Car()

  def frames(self, ci, *, main, button=0, cruise=0, reverse=0, brake=0, kph=70., parkbrake=0, setting=0,
             driver=0, eps=0, hands=0, gas=0):
    if not hasattr(self, 'packers') or self.packed_ci is not ci:
      ci.update([])
      self.packed_ci, self.packers = ci, {bus: CANPacker(p.dbc.name) for bus, p in ci.can_parsers.items()}
    wanted = {
      'SCM_BUTTONS': {'CRUISE_BUTTONS': button, 'CRUISE_SETTING': setting},
      'STEER_STATUS': {'STEER_TORQUE_SENSOR': driver, 'STEER_STATUS': eps},
      'WHEEL_SPEEDS': {f'WHEEL_SPEED_{w}': kph for w in ('FL', 'FR', 'RL', 'RR')},
      'CAR_SPEED': {'CAR_SPEED': kph},
      'POWERTRAIN_DATA': {'ACC_STATUS': cruise, 'BRAKE_PRESSED': brake, 'BRAKE_SWITCH': brake, 'PEDAL_GAS': gas},
      'SEATBELT_STATUS': {'SEATBELT_DRIVER_LATCHED': 1},
      ci.CS.car_state_scm_msg: {'MAIN_ON': main, 'REVERSE_LIGHT': reverse, 'PARKING_BRAKE_ON': parkbrake},
      'ACC_HUD': {'CRUISE_SPEED': 45.0},
      'CRUISE': {'CRUISE_SPEED_PCM': 45.0},
    }
    lane_keep = self.factory_lane_keep is not None and self.factory_lane_keep.on
    camera = {'LKAS_HUD': {'LKAS_READY': int(lane_keep), 'STEERING_REQUIRED': int(lane_keep and hands > 0), 'BEEP': int(lane_keep and hands > 1)}}
    out = []
    for bus, parser in ci.can_parsers.items():
      for address in sorted(parser.addresses):
        name = parser.dbc.addr_to_msg[address].name
        self.assertNotIn(name, ('ENGINE_DATA', 'GEARBOX_AUTO', 'GEARBOX_CVT'))
        out.append(self.packers[bus].make_can_msg(name, parser.bus, wanted.get(name, {}) if bus == Bus.pt else camera.get(name, {})))
    return out

  def drive(self, alpha=False, extra_fault=0, script=None, ticks=220, cluster=False, kept_fault=None, late=(), trouble=None):
    """``kept_fault`` is a panda diagnostic, by name, and the tick from which the panda reports it for good; in the ticks
    of ``late`` selfdrived does not get its turn. ``trouble`` is what selfdrived finds wrong by itself, by tick."""
    trouble = trouble or {}
    safety = libsafety_py.libsafety
    rows = []
    with (OpenpilotPrefix(), patch('opendbc.car.honda.interface.disable_ecu', return_value=True),
          patch.dict(os.environ, {'SIMULATION': '1', 'AOL_REPLAY_RUNTIME': '0', 'FINGERPRINT': 'ACURA_INTEGRA',
                                  'SKIP_FW_QUERY': '', 'DISABLE_FW_CACHE': '1'})):
      card = self.make_car(alpha, cluster)
      camera = CANPacker(DBC[CAR.ACURA_INTEGRA][Bus.pt])
      cp, ci = card.CP, card.CI
      word = (16394 if alpha else 16392) | (8192 if cluster else 0)
      self.assertEqual(card.civic_cluster is not None, cluster)
      self.assertEqual((cp.carFingerprint, cp.fingerprintSource, cp.transmissionType),
                       (CAR.ACURA_INTEGRA, structs.CarParams.FingerprintSource.fixed, structs.CarParams.TransmissionType.manual))
      self.assertEqual((cp.safetyConfigs[0].safetyParam, cp.alternativeExperience, cp.openpilotLongitudinalControl), (word, 32, alpha))
      sd, controls = SelfdriveD(CP=cp), Controls()
      found = sd.update_events

      def update_events(CS):
        found(CS)
        for name in trouble.get(tick, ()):
          sd.events.add(name)
      sd.update_events = update_events
      safety.init_tests()
      safety.set_alternative_experience(32)
      self.assertEqual(safety.set_safety_hooks(cp.safetyConfigs[0].safetyModel.raw, word), 0)
      safety.set_aol_test_heartbeat(False)
      pandad = PandadOrder(safety, Path(os.environ['HONDA_NATIVE_LIBRARY']), Path(os.environ['HONDA_PANDAD_BRIDGE']))
      pandad.reported_diagnostic_mask = DIAGNOSTIC | extra_fault
      tx = CANParser(ci.CC.packer.dbc.name, [('STEERING_CONTROL', 100)], ci.CC.CAN.lkas)
      driven, new, latest, control, receipt = {}, {}, {}, {}, None
      base = time.monotonic_ns() + 100_000_000
      try:
        for tick in range(ticks):
          now = base + tick * 10_000_000
          safety.set_timer((now // 1000) & 0xFFFF_FFFF)
          cruise = 101 <= tick < 140
          can = self.frames(ci, **(script(tick) if script is not None else {
            'main': int(tick >= 40), 'button': 3 if tick == 100 else 2 if tick == 140 else 0,
            'cruise': int(cruise and not alpha), 'reverse': int(180 <= tick < 200)}))
          can += camera_objects(camera, tick)
          if cluster:
            card.civic_cluster.sample = road(now)
          for address, data, bus in can:
            safety.safety_rx_hook(libsafety_py.make_CANPacket(address, bus, data))
          safety.safety_tick()
          panda = messaging.new_message('pandaStates', 1, valid=True, logMonoTime=now)
          state = panda.pandaStates[0]
          state.safetyModel, state.safetyParam, state.alternativeExperience = cp.safetyConfigs[0].safetyModel, word, 32
          state.ignitionLine = True
          state.faults = ['interruptRateCan2'] + (['relayMalfunction'] if extra_fault else [])
          if kept_fault is not None and tick >= kept_fault[1]:
            state.faults = [str(fault) for fault in state.faults] + [kept_fault[0]]
            pandad.reported_diagnostic_mask |= 1 << log.PandaState.FaultType.schema.enumerants[kept_fault[0]]
          state.controlsAllowed = bool(safety.get_controls_allowed())
          state.safetyRxChecksInvalid = not bool(safety.safety_config_valid()) if tick > 5 else False
          device = messaging.new_message('deviceState', valid=True, logMonoTime=now)
          device.deviceState.started, device.deviceState.startedMonoTime = True, 500_000_000
          peers = [panda.as_reader(), device.as_reader()]
          peers += [latest['carControl']] if 'carControl' in latest else []
          peers += [new[s] for s in ('onroadEvents', 'aolAxisState', 'selfdriveState') if s in new]
          peers += [receipt.as_reader()] if receipt is not None else []
          card.sm.update_msgs((now + 1000) / 1e9, peers)
          published, real_new = {}, messaging.new_message

          def stamped(service, size=None, _new=real_new, _now=now, **kwargs):
            kwargs.setdefault('logMonoTime', _now)
            return _new(service, size, **kwargs)

          def sent(service, msg, _p=published):
            _p[service] = messaging.log_from_bytes(msg if isinstance(msg, bytes) else msg.to_bytes())

          with (patch.object(card.sm, 'update'),
                patch('openpilot.selfdrive.car.card.messaging.drain_sock_raw', return_value=[b'can']),
                patch('openpilot.selfdrive.car.card.can_capnp_to_list', return_value=[(now, can)]),
                patch('openpilot.selfdrive.car.card.REPLAY', False),
                patch('openpilot.selfdrive.car.card.time.monotonic_ns', return_value=now + 2000),
                patch('openpilot.selfdrive.car.card.time.monotonic', return_value=(now + 2000) / 1e9),
                patch('openpilot.selfdrive.car.card.time.clock_gettime_ns', return_value=now + 2000),
                patch('openpilot.selfdrive.car.card.messaging.new_message', side_effect=stamped),
                patch.object(card.pm, 'send', side_effect=sent)):
            card.step()
          absent = messaging.new_message('aolSafetyWire', 0, valid=False, logMonoTime=now)
          new = {} if tick in late else selfdrive_step(
            sd, published, receipt if receipt is not None else absent, control, cp, safety, now,
            calibration='calibrated', panda_health=panda.as_reader())
          driven.update(new)
          if tick % 10 == 0:
            receipt, _ = pandad.step(driven, published, now)
          feed(controls, now, tick, enabled=sd.enabled, active=sd.active)
          plan = messaging.new_message('longitudinalPlan', valid=True, logMonoTime=now)
          plan.longitudinalPlan.aTarget = 0.5
          peers = [published['carState'], published['carOutput'], plan.as_reader()]
          peers += [new[s] for s in ('selfdriveState', 'onroadEvents', 'aolAxisState') if s in new]
          if tick % 5 == 0:
            model = messaging.new_message('modelV2', valid=True, logMonoTime=now)
            model.modelV2 = controls.sm['modelV2'].as_builder()
            model.modelV2.action.desiredCurvature = 0.001
            peers.append(model.as_reader())
          peers += [receipt.as_reader()] if receipt is not None else []
          controls.sm.update_msgs((now + 1000) / 1e9, peers)
          control = {}

          def capture(service, message, _c=control):
            _c[service] = messaging.log_from_bytes(message if isinstance(message, bytes) else message.to_bytes())

          with (patch('openpilot.selfdrive.controls.controlsd.time.monotonic_ns', return_value=now + 2000),
                patch('openpilot.cereal.messaging.time.monotonic', return_value=(now + 2000) / 1e9),
                patch.object(controls.pm, 'send', side_effect=capture)):
            controls.publish(*controls.state_control())
          latest.update(control)
          blocked, dash, hands_on, buttons = 0, [], None, []
          if 'sendcan' in published:
            for m in published['sendcan'].sendcan:
              ok = safety.safety_tx_hook(libsafety_py.make_CANPacket(m.address, m.src, m.dat))
              if m.address in (LANE_PATH, HUD_OBJECTS, LKAS_HUD_2):
                dash.append((m.address, bytes(m.dat), ok))
              if m.address == 0x296:
                self.assertEqual(m.src, 2)
                blocked += not ok
                buttons.append(((m.dat[0] >> 5) & 7, (m.dat[0] >> 2) & 3))
              if m.address == 0x33D and m.src == 0:
                hands_on = (m.dat[1] & 1, m.dat[2] & 3)
              if m.address == 0xE4:
                blocked += not ok
                tx.update([(now, [(m.address, bytes(m.dat), m.src)])])
          if self.factory_lane_keep is not None:
            self.factory_lane_keep.see(tick, buttons)
          cs, cc = published['carState'].carState, control['carControl'].carControl
          rows.append(SimpleNamespace(
            tick=tick, can=cs.canValid, main=cs.cruiseState.available, cruise=cs.cruiseState.enabled, enabled=sd.enabled,
            lat=cc.latActive, long=cc.longActive, permission=int(safety.aol_get_permission_mask()),
            controls=bool(safety.get_controls_allowed()), torque=tx.vl['STEERING_CONTROL']['STEER_TORQUE'], blocked=blocked, dash=dash,
            wheel=str(published['slcCruiseEvent'].slcCruiseEvent.wheelAction.buttonKey) if 'slcCruiseEvent' in published else '',
            events=tuple(str(e.name) for e in new['onroadEvents'].onroadEvents) if 'onroadEvents' in new else None,
            alert=new['selfdriveState'].selfdriveState.alertText1 if 'selfdriveState' in new else '', hands_on=hands_on, buttons=buttons,
            factory=self.factory_lane_keep is not None and self.factory_lane_keep.on,
            alert_status=str(new['selfdriveState'].selfdriveState.alertStatus) if 'selfdriveState' in new else '',
            alert_sound=str(new['selfdriveState'].selfdriveState.alertSound) if 'selfdriveState' in new else '',
            alert_detail=new['selfdriveState'].selfdriveState.alertText2 if 'selfdriveState' in new else ''))
      finally:
        pandad.close()
    return rows

  def check(self, rows):
    at = {row.tick: row for row in rows}
    for row in rows[20:]:
      self.assertTrue(row.can, row)
      self.assertNotIn('controlsMismatch', row.events or (), row)
      if row.tick not in (180, 181):  # the panda sees reverse before the last command built in drive arrives
        self.assertEqual(row.blocked, 0, row)
    self.assertFalse(at[38].lat or at[38].enabled, at[38])
    # Cruise main alone: lane keep only
    self.assertTrue(at[90].lat and at[90].permission & 1 and at[90].torque != 0, at[90])
    self.assertFalse(at[90].enabled or at[90].long or at[90].controls, at[90])
    # Set adds cruise
    self.assertTrue(at[135].enabled and at[135].lat and at[135].controls, at[135])
    # Cancel leaves lane keep on
    self.assertTrue(at[175].lat and not at[175].enabled and not at[175].controls, at[175])
    # Reverse removes steering
    self.assertFalse(at[195].lat or at[195].permission & 1, at[195])

  def test_stock_cruise(self):
    self.check(self.drive())

  def test_openpilot_longitudinal(self):
    rows = self.drive(alpha=True)
    self.check(rows)
    self.assertTrue(rows[135].long)

  def test_cruise_button_owns_lane_keep(self):
    # Cruise button while parked with the parking brake on, drive off, set, brake (stock cruise drops), cruise button off, then on again.
    def script(tick):
      return {'main': int(40 <= tick < 260 or tick >= 300), 'kph': min(70., max(0., (tick - 80) * 1.5)), 'parkbrake': int(tick < 75),
              'button': 3 if tick == 160 else 0, 'cruise': int(161 <= tick < 200), 'brake': int(200 <= tick < 230)}
    rows = self.drive(script=script, ticks=340)
    self.assertFalse(any('controlsMismatch' in (row.events or ()) for row in rows[20:]))
    # Armed but not steering at a standstill, then steering below the 25 mph cruise minimum
    self.assertTrue(rows[70].permission & 1, rows[70])
    self.assertFalse(any(row.lat or row.torque for row in rows[:80]))
    self.assertTrue(rows[100].lat and not rows[100].enabled, rows[100])
    self.assertTrue(rows[150].lat and not rows[150].enabled and not rows[150].controls, rows[150])
    self.assertTrue(rows[195].lat and rows[195].enabled and rows[195].controls, rows[195])
    self.assertTrue(rows[220].lat and not rows[220].enabled and not rows[220].controls, rows[220])
    self.assertTrue(rows[255].lat and not rows[255].enabled, rows[255])
    self.assertFalse(rows[290].lat or rows[290].permission, rows[290])
    self.assertTrue(rows[335].lat and not rows[335].enabled, rows[335])

  def test_the_cruise_button_works_again_after_a_short_trouble_at_any_speed(self):
    # Below the cruise minimum one refused moment used to hold lane keep back until the comma was restarted.
    for kph in (12., 20., 33., 70.):
      for off in (320, 400):  # soon after it, and later
        with self.subTest(kph=kph, off=off):
          rows = self.drive(ticks=700, script=lambda t, v=kph, o=off: {
            'main': int(40 <= t < o or t >= o + 30), 'kph': v, 'eps': 5 if 200 <= t < 230 else 0})
          self.assertTrue(rows[195].lat, rows[195])
          self.assertFalse(any(row.lat for row in rows[205:230]))
          self.assertFalse(any(row.lat for row in rows[off + 2:off + 30]))
          self.assertTrue(all(row.lat and row.permission & 1 for row in rows[off + 60:]), rows[off + 60])
          self.assertFalse([row for row in rows[off + 30:] if 'Lane Keep Is Off' in row.alert])

  def test_a_press_is_not_lost_when_selfdrived_answers_late(self):
    # It then still answers to the moment before the press, when cruise was off.
    for kph in (20., 90.):
      for late in ((340,), (340, 341, 342), (338, 339, 340, 341, 342), (341, 342)):
        with self.subTest(kph=kph, late=late):
          rows = self.drive(ticks=480, late=late, script=lambda t, v=kph: {
            'main': int(40 <= t < 300 or t >= 340), 'kph': v, 'gas': 40, 'button': int(294 <= t < 310 or 322 <= t < 338)})
          self.assertFalse(any(row.lat for row in rows[303:340]))
          self.assertTrue(all(row.lat and row.permission & 1 for row in rows[380:]), rows[380])
          self.assertFalse([row for row in rows[340:] if 'Lane Keep Is Off' in row.alert])

  def test_a_press_waits_while_messages_come_late_but_not_through_a_fault(self):
    names = log.OnroadEvent.EventName

    def script(tick):
      return {'main': int(tick < 100 or tick >= 340), 'kph': 110}
    for name in (names.commIssue, names.commIssueAvgFreq, names.selfdrivedLagging):
      for start, count in ((339, 2), (340, 1), (341, 8)):
        with self.subTest(name=name, start=start, count=count):
          bad = dict.fromkeys(range(start, start + count), (name,))
          rows = self.drive(ticks=480, script=script, trouble=bad)
          self.assertFalse(any(rows[t].lat for t in bad))
          self.assertTrue(all(row.lat and row.permission for row in rows[380:]), [t for t in range(380, 480) if not rows[t].lat])
    for name, count in ((names.commIssue, 80), (names.vehicleSensorsInvalid, 8)):
      with self.subTest(name=name, count=count):
        rows = self.drive(ticks=480, script=script, trouble=dict.fromkeys(range(340, 340 + count), (name,)))
        self.assertFalse(any(row.lat for row in rows[340:]))

  def test_cruise_that_goes_off_just_before_its_button_was_the_drivers_press(self):
    for cruise in (False, True):
      with self.subTest(cruise=cruise):
        rows = self.drive(ticks=1040, script=lambda t, c=cruise: {
          'main': int(40 <= t < 900), 'button': 3 if c and 640 <= t < 652 else int(902 <= t < 916), 'cruise': int(c and 652 <= t < 900)})
        self.assertFalse([row for row in rows[904:] if row.alert_status != 'normal' or 'Still Off' in row.alert])
        self.assertEqual(any(row.alert == 'Cruise Off' for row in rows[904:]), cruise)
    # Without the button it was not the driver, and the alarm stays.
    rows = self.drive(ticks=1040, script=lambda t: {'main': int(40 <= t < 900), 'button': 3 if 640 <= t < 652 else 0, 'cruise': int(652 <= t < 900)})
    self.assertEqual(rows[1000].alert_status, 'critical')

  def test_a_kept_panda_diagnostic_does_not_end_or_hold_back_lane_keep(self):
    def script(tick):
      return {'main': int(40 <= tick < 300 or tick >= 340)}
    for name in ('timer', 'interruptRateSoundDma', 'interruptRateCan1', 'registerDivergent'):
      with self.subTest(name):
        rows = self.drive(script=script, ticks=460, kept_fault=(name, 200))
        self.assertTrue(all(row.lat for row in (*rows[60:295], *rows[370:])))
    rows = self.drive(script=script, ticks=700, kept_fault=('selfTestRam', 200))
    self.assertFalse(any(row.lat or row.permission for row in rows[210:]))
    self.assertIn(('Lane Keep Is Off', 'Safety chip fault: selfTestRam. Restart the comma'), {(row.alert, row.alert_detail) for row in rows})

  def test_lane_keep_returns_after_takeover(self):
    # Hard steering makes this EPS refuse torque (NO_TORQUE_ALERT_1). Drive logs show it at about 3000 driver torque.
    def takeover(tick):
      return {'main': int(tick >= 40), 'driver': 3000 if 200 <= tick < 300 else 0, 'eps': 2 if 220 <= tick < 310 else 0}

    def cruise(tick, end):
      return takeover(tick) | {'button': 3 if tick == 100 else 0, 'cruise': int(101 <= tick < end)}
    cases = {
      'below cruise minimum': lambda t: takeover(t) | {'kph': 20.},
      'braking': lambda t: takeover(t) | {'kph': 20., 'brake': int(230 <= t < 270)},
      'slowing through the minimum': lambda t: takeover(t) | {'kph': max(20., 70. - max(0, t - 210) * .6)},
      'speeding up through the minimum': lambda t: takeover(t) | {'kph': min(70., 20. + max(0, t - 210) * .5)},
      'stopping': lambda t: takeover(t) | {'kph': 0. if 240 <= t < 320 else 20., 'brake': int(225 <= t < 325)},
      'cruise on': lambda t: cruise(t, 999),
      'cruise on, brake': lambda t: cruise(t, 235) | {'brake': int(230 <= t < 300)},
      'cruise on, cancel': lambda t: cruise(t, 229) | ({'button': 2} if t == 226 else {}),
    }
    for name, script in cases.items():
      with self.subTest(name):
        rows = self.drive(script=script, ticks=400)
        self.assertTrue(rows[195].lat, rows[195])
        self.assertFalse(any(row.lat or row.torque for row in rows[222:305]), 'steered while the EPS refused')
        self.assertTrue(rows[-1].lat and rows[-1].permission & 1, rows[-1])
        self.assertFalse(any('controlsMismatch' in (row.events or ()) for row in rows[20:]))
    rows = self.drive(script=lambda t: takeover(t) | {'main': int(40 <= t < 250)}, ticks=400)
    self.assertFalse(any(row.lat or row.permission for row in rows[260:]), 'cruise button must still turn lane keep off')

  def test_factory_lane_keep_is_switched_off_so_cruise_never_wants_hands(self):
    # Its LKAS button was pressed before cruise was set. A hands-on warning is due 13 s later; the button must win long before.
    self.factory_lane_keep = FactoryLaneKeep()
    rows = self.drive(script=lambda t: {'main': int(t >= 40), 'button': 3 if t == 100 else 0, 'cruise': int(t >= 101), 'hands': int(t >= 700)}, ticks=800)
    self.assertFalse(any(row.blocked for row in rows[20:]))
    self.assertEqual(self.factory_lane_keep.presses, 1)
    self.assertFalse(any(row.buttons for row in rows[:101]), 'pressed without cruise')
    self.assertFalse(any(row.factory for row in rows[340:]))
    self.assertTrue(all(row.lat and row.enabled for row in rows[330:]))
    self.assertFalse([row for row in rows if 'LKAS' in row.alert or 'Cruise' in row.alert])
    self.assertEqual({row.hands_on for row in rows if row.hands_on is not None}, {(0, 0)})

  def test_missed_or_double_presses_are_corrected(self):
    self.factory_lane_keep = FactoryLaneKeep(flaky=True)
    rows = self.drive(script=lambda t: {'main': int(t >= 40), 'button': 3 if t == 100 else 0, 'cruise': int(t >= 101)}, ticks=900)
    self.assertEqual(self.factory_lane_keep.presses, 3)
    self.assertFalse(rows[-1].factory or rows[-1].buttons)
    self.assertFalse(any(row.blocked for row in rows[20:]))

  def test_factory_lane_keep_already_off_is_never_touched(self):
    self.factory_lane_keep = FactoryLaneKeep(on=False)
    rows = self.drive(script=lambda t: {'main': int(t >= 40), 'button': 3 if t == 100 else 0, 'cruise': int(t >= 101)}, ticks=500)
    self.assertFalse(any(row.buttons for row in rows))

  def test_the_drivers_buttons_come_first(self):
    self.factory_lane_keep = FactoryLaneKeep(deaf=True)
    rows = self.drive(script=lambda t: {'main': int(t >= 40), 'button': 3 if t == 100 else 4 if 310 <= t < 330 else 0, 'cruise': int(t >= 101),
                                        'setting': 1 if 600 <= t < 620 else 0}, ticks=700)
    self.assertTrue(any(row.buttons for row in rows[300:310]))
    self.assertFalse(any(row.buttons for row in (*rows[312:520], *rows[602:700])))

  def test_factory_lane_keep_that_stays_on_asks_for_its_button_and_cruise_loss_is_not_red(self):
    self.factory_lane_keep = FactoryLaneKeep(deaf=True)

    def script(tick):
      return {'main': int(tick >= 40), 'button': 3 if tick == 100 else 0, 'cruise': int(101 <= tick < 1700),
              'hands': 2 if 1600 <= tick < 1730 else 1 if 1500 <= tick < 1600 else 0}
    rows = self.drive(script=script, ticks=2200)
    self.assertEqual(self.factory_lane_keep.presses, 5)  # then it gives up
    self.assertFalse(any(row.blocked for row in rows[20:] if row.tick < 1700))
    self.assertEqual({row.hands_on for row in rows if row.hands_on is not None}, {(0, 0)})
    for tick, sound in ((1520, 'prompt'), (1620, 'promptRepeat')):
      self.assertEqual((rows[tick].alert, rows[tick].alert_sound), ('Press the LKAS Button', sound), rows[tick])
    off = rows[1720]
    self.assertEqual((off.alert, off.alert_status, off.alert_detail), ('Cruise Is Off', 'userPrompt', 'Acura lane keep ended it. Still steering'))
    self.assertTrue(all(row.lat for row in rows[200:]))
    self.assertFalse([row for row in rows if row.alert_status == 'critical'])
    self.assertFalse(rows[-1].alert)

  def test_cruise_loss_stays_red_when_steering_ends_too(self):
    rows = self.drive(script=lambda t: {'main': int(40 <= t < 200), 'button': 3 if t == 100 else 0, 'cruise': int(101 <= t < 200)}, ticks=240)
    self.assertFalse(rows[230].lat)
    self.assertFalse([row for row in rows if 'Still steering' in row.alert_detail])

  def test_dash_drawing(self):
    for alpha in (False, True):
      with self.subTest(alpha=alpha):
        rows = self.drive(alpha=alpha, cluster=True, script=lambda t, a=alpha: {
          'main': int(t >= 40), 'button': 3 if t == 100 else 0, 'cruise': int(t >= 101 and not a)}, ticks=420)
        self.assertTrue(rows[90].lat and rows[90].torque and not rows[90].enabled, rows[90])
        self.assertTrue(rows[-1].lat and rows[-1].enabled and rows[-1].controls, rows[-1])
        self.assertFalse(any(row.blocked for row in rows[20:]))
        self.assertFalse(any('controlsMismatch' in (row.events or ()) for row in rows[20:]))
        sent = [frame for row in rows[60:] for frame in row.dash]
        self.assertTrue(all(ok for _, _, ok in sent))
        self.assertEqual([sum(a == address for a, _, _ in sent) for address in (LANE_PATH, HUD_OBJECTS, LKAS_HUD_2)], [180, 180, 18])
        shown = CANParser(DBC[CAR.ACURA_INTEGRA][Bus.pt], [('LANE_PATH', 0), ('HUD_OBJECTS', 0), ('LKAS_HUD_2', 0)], 0)
        cars, lanes = set(), set()
        for i, (address, data, _) in enumerate(sent[len(sent) // 2:]):
          shown.update([(i + 1, [(address, data, 0)])])
          if address == HUD_OBJECTS and shown.vl['HUD_OBJECTS']['OBJECT_ID']:
            car = shown.vl['HUD_OBJECTS']
            cars.add(((int(car['MUX']) - 1) % 16, int(car['IS_LEAD_CAR']), round(car['LONG_DIST'])))
          elif address == LKAS_HUD_2:
            lanes.add((int(shown.vl['LKAS_HUD_2']['LEFT_LANE']), int(shown.vl['LKAS_HUD_2']['RIGHT_LANE'])))
        self.assertEqual(lanes, {(3, 3)})
        self.assertIn((3, 0, 12), cars)  # the camera's car beside us
        self.assertNotEqual(shown.vl['LANE_PATH']['PATH_OFFSET_1'], 2047)
        if not alpha:  # the test's planner has no lead for openpilot longitudinal
          self.assertIn((0, 1, 40), cars)  # the model's car ahead

  def test_dash_lanes_are_on_from_the_first_start_with_factory_lane_keep_off(self):
    self.first_start, self.factory_lane_keep = True, FactoryLaneKeep(on=False)
    rows = self.drive(cluster=True, script=lambda t: {'main': int(t >= 40)}, ticks=300)
    self.assertFalse(any(row.buttons or row.blocked for row in rows[20:]))
    lanes = [data for row in rows[150:] for address, data, ok in row.dash if address == LKAS_HUD_2 and ok]
    self.assertTrue(lanes)
    shown = CANParser(DBC[CAR.ACURA_INTEGRA][Bus.pt], [('LKAS_HUD_2', 0)], 0)
    for i, data in enumerate(lanes):
      shown.update([(i + 1, [(LKAS_HUD_2, data, 0)])])
      self.assertEqual((shown.vl['LKAS_HUD_2']['LEFT_LANE'], shown.vl['LKAS_HUD_2']['RIGHT_LANE']), (3, 3))

  def test_turning_the_dash_lanes_off_stays_off(self):
    with OpenpilotPrefix():
      (starpilot_storage_root() / DEFAULT_ON_MARKER).unlink(missing_ok=True)
      params = Params()
      cp = CarInterface.get_params(CAR.ACURA_INTEGRA, gen_empty_fingerprint(), [], False, False, False)
      cp.fingerprintSource = structs.CarParams.FingerprintSource.fixed
      params.put_bool('HondaCivicCluster', False, block=True)
      default_on(cp, params)
      self.assertTrue(params.get_bool('HondaCivicCluster'))
      params.put_bool('HondaCivicCluster', False, block=True)
      default_on(cp, params)
      self.assertFalse(params.get_bool('HondaCivicCluster'))

  def test_dash_setting_off_sends_nothing(self):
    rows = self.drive(ticks=120)
    self.assertFalse(any(row.dash for row in rows))

  def test_holding_lkas_saves_one_clip(self):
    def holds(start, end):
      rows = self.drive(script=lambda t: {'main': int(t >= 40), 'setting': int(start <= t < end)}, ticks=460)
      self.assertTrue(all(row.lat and row.permission & 1 for row in rows[90:]))
      return [row.tick for row in rows if row.wheel == 'LKASButtonControl']
    self.assertEqual(holds(150, 190), [])
    ticks = holds(150, 400)
    self.assertEqual(len(ticks), 1)
    self.assertTrue(248 <= ticks[0] <= 254, ticks)

  def test_stock_lkas_button_does_not_change_lane_keep(self):
    rows = self.drive(script=lambda t: {'main': int(t >= 40), 'setting': int(150 <= t < 170)}, ticks=260)
    self.assertTrue(all(row.lat and row.permission & 1 for row in rows[90:]))

  def test_parking_brake_while_moving_still_blocks(self):
    rows = self.drive(script=lambda tick: {'main': int(tick >= 40), 'parkbrake': int(tick >= 80)}, ticks=120)
    self.assertTrue(rows[75].lat, rows[75])
    self.assertFalse(rows[110].lat, rows[110])

  def test_other_faults_still_block(self):
    rows = self.drive(extra_fault=1)
    self.assertFalse(any(row.lat or row.enabled for row in rows))
    self.assertTrue(any('controlsMismatch' in (row.events or ()) for row in rows[20:]))


if __name__ == '__main__':
  unittest.main()
