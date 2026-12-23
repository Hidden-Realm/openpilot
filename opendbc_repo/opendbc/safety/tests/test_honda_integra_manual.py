#!/usr/bin/env python3
"""6MT Integra: no ENGINE_DATA (0x158) and no gearbox message in the panda safety checks."""
import unittest

from opendbc.car import structs
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.stock_aol import qualified
from opendbc.car.honda.values import CAR, HondaSafetyFlags
from opendbc.safety.tests.common import CANPackerSafety
from opendbc.safety.tests.libsafety import libsafety_py

STOCK = int(HondaSafetyFlags.RADARLESS | HondaSafetyFlags.INTEGRA_MANUAL)
DASH = 8192


class TestHondaIntegraManual(unittest.TestCase):
  def setUp(self):
    self.safety = libsafety_py.libsafety
    self.packer = CANPackerSafety("honda_bosch_radarless_generated")
    self.us = 1_000_000

  def tearDown(self):
    self.safety.set_alternative_experience(0)
    self.safety.set_aol_test_heartbeat(False)

  def configure(self, alternative_experience=32, param=STOCK):
    self.safety.set_alternative_experience(alternative_experience)
    self.assertEqual(self.safety.set_safety_hooks(structs.CarParams.SafetyModel.hondaBosch, param), 0)
    self.safety.init_tests()
    self.safety.set_alternative_experience(alternative_experience)

  def drive(self, main=True, reverse=False, button=0, pcm=False, speed=0, frames=10):
    for _ in range(frames):
      self.us += 10_000
      self.safety.set_timer(self.us)
      for name, values in (
        ("SCM_FEEDBACK", {"MAIN_ON": main, "REVERSE_LIGHT": reverse}),
        ("SCM_BUTTONS", {"CRUISE_BUTTONS": button}),
        ("POWERTRAIN_DATA", {"ACC_STATUS": pcm}),
        ("WHEEL_SPEEDS", {f"WHEEL_SPEED_{w}": speed for w in ("FL", "FR", "RL", "RR")}),
        ("STEER_STATUS", {}),
      ):
        self.assertTrue(self.safety.safety_rx_hook(self.packer.make_can_msg_safety(name, 0, values)), name)
      self.safety.set_aol_test_heartbeat(True)
      self.safety.aol_set_host_request(1)
    self.safety.safety_tick()

  def test_params(self):
    cp = CarInterface.get_params(CAR.ACURA_INTEGRA, {i: {} for i in range(8)}, [], False, False, False)
    self.assertEqual(cp.transmissionType, structs.CarParams.TransmissionType.manual)
    self.assertEqual(cp.safetyConfigs[0].safetyParam, STOCK)
    self.assertTrue(qualified(cp))
    cp = CarInterface.get_params(CAR.ACURA_INTEGRA, {0: {0x1A3: 8}, 1: {}, 2: {}}, [], False, False, False)
    self.assertEqual(cp.safetyConfigs[0].safetyParam, int(HondaSafetyFlags.RADARLESS))

  def test_main_gives_lateral_only_and_set_adds_cruise(self):
    self.configure()
    self.drive(main=False)
    self.assertEqual(self.safety.aol_get_permission_mask(), 0)
    self.drive()
    self.assertTrue(self.safety.safety_config_valid())
    self.assertFalse(self.safety.get_controls_allowed())
    self.assertEqual(self.safety.aol_get_permission_mask(), 1)
    self.drive(button=3)
    self.drive(pcm=True)
    self.assertTrue(self.safety.get_controls_allowed())
    self.drive(main=False)
    self.assertEqual(self.safety.aol_get_permission_mask(), 0)

  def test_dash_messages_need_the_exact_dash_param(self):
    debug = self.safety.set_safety_hooks(structs.CarParams.SafetyModel.allOutput, 0) == 0
    frames = [self.packer.make_can_msg_safety(name, 0, {}) for name in ("LANE_PATH", "HUD_OBJECTS", "LKAS_HUD_2")]
    acc_control = self.packer.make_can_msg_safety("ACC_CONTROL", 0, {})
    for param, allowed in ((STOCK, False), (STOCK | 2, False), (STOCK | DASH, debug), (STOCK | DASH | 2, debug),
                           (int(HondaSafetyFlags.RADARLESS) | DASH, False)):
      with self.subTest(param=param):
        self.configure(param=param)
        self.assertEqual([bool(self.safety.safety_tx_hook(frame)) for frame in frames], [allowed] * 3)
        if not param & 2:
          self.assertFalse(self.safety.safety_tx_hook(acc_control))  # stock ACC keeps its own cruise commands

  def test_dash_param_keeps_lane_keep(self):
    self.configure(param=STOCK | DASH)
    self.drive(main=False)
    self.drive()
    self.assertEqual(self.safety.aol_get_permission_mask(), 1)
    self.drive(reverse=True)
    self.assertEqual(self.safety.aol_get_permission_mask(), 0)

  def test_reverse_blocks_lateral(self):
    self.configure()
    self.drive(main=False)
    self.drive()
    self.drive(reverse=True)
    self.assertEqual(self.safety.aol_get_permission_mask(), 0)

  def test_moving_from_wheel_speeds(self):
    self.configure()
    self.drive()
    self.assertFalse(self.safety.get_vehicle_moving())
    self.drive(speed=30)
    self.assertTrue(self.safety.get_vehicle_moving())


if __name__ == "__main__":
  unittest.main()
