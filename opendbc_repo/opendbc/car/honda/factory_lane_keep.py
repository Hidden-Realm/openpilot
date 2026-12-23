"""Turn off the factory lane keep on a manual Integra while openpilot steers with the factory cruise control.

The camera's lane keep runs unseen behind openpilot. When it feels no hands on the wheel it warns, then turns
off the factory cruise too. It is off after every engine start and toggled by the LKAS button on the wheel, so
press that button for the driver whenever it is on.
"""
from opendbc.car.honda import hondacan
from opendbc.car.honda.cluster_profile import integra_manual
from opendbc.car.honda.values import CruiseSettings

PRESS_FRAMES = 20     # 0.2 s, about as long as a driver's press; sent every frame like the cancel and resume buttons
SETTLE_FRAMES = 200   # 2 s for the camera to answer; the button toggles, so never press before it has
MAX_PRESSES = 5


def factory_lane_keep_on(CP, lkas_hud) -> bool:
  return bool(integra_manual(CP) and not CP.openpilotLongitudinalControl and lkas_hud and lkas_hud['LKAS_READY'])


def hands_on_warning(CP, lkas_hud) -> int:
  """The factory lane keep asking for hands on the wheel: 0 = no, 1 = shown, 2 = shown and beeping."""
  if not factory_lane_keep_on(CP, lkas_hud) or not lkas_hud['STEERING_REQUIRED']:
    return 0
  return 2 if lkas_hud['BEEP'] else 1


class FactoryLaneKeepOff:
  def __init__(self):
    self.pressing = 0
    self.wait = 0
    self.presses = 0

  def update(self, packer, can, CP, CC, CS):
    self.wait = max(0, self.wait - 1)
    if CS.cruise_buttons or CS.cruise_setting or CC.cruiseControl.cancel or CC.cruiseControl.resume or CS.out.brakePressed:
      # The driver's own buttons come first
      self.pressing, self.wait = 0, SETTLE_FRAMES
      return []
    # Without cruise there is nothing to lose, and panda only allows the cancel button
    if not CS.out.cruiseState.enabled or not CC.enabled:
      self.pressing = self.presses = 0
      return []
    if not self.pressing:
      if not factory_lane_keep_on(CP, CS.lkas_hud):
        self.presses = 0
        return []
      if self.wait or self.presses >= MAX_PRESSES:
        return []
      self.pressing, self.presses = PRESS_FRAMES, self.presses + 1
    self.pressing -= 1
    if not self.pressing:
      self.wait = SETTLE_FRAMES
    return [hondacan.spam_buttons_command(packer, can, 0, CP, cruise_setting=CruiseSettings.LKAS,
                                          ambient_light=CS.scm_ambient_light, bus=can.camera)]
