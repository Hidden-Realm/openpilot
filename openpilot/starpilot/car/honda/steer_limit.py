import math

from openpilot.common.realtime import DT_CTRL
from openpilot.starpilot.car.honda.aol import manual_integra

MIN_SPEED = 5.         # m/s; the general warning starts at 10
FULL_TORQUE = 0.99
FULL_TORQUE_TIME = 0.8
MIN_LATERAL_ACCEL = 0.5
HANDS_OFF_TIME = 0.5   # s without a steering override; the general warning waits 2


class IntegraSteerLimit:
  """Warn when full steering torque still isn't turning the car as far as asked.

  The general warning also needs a 20% shortfall, so the torque bar could sit full without a warning.
  """
  def __init__(self, CP):
    self.enabled = manual_integra(CP)
    self.full_time = 0.
    self.hands_off_time = 0.

  def update(self, CS, lac, desired_curvature: float, curvature: float) -> bool:
    if not self.enabled:
      return False
    self.hands_off_time = 0. if CS.steeringPressed else self.hands_off_time + DT_CTRL
    desired, actual = desired_curvature * CS.vEgo ** 2, curvature * CS.vEgo ** 2
    output = float(getattr(lac, 'output', 0.))
    short = (all(math.isfinite(x) for x in (desired, actual, output)) and abs(desired) > MIN_LATERAL_ACCEL and
             (desired * actual <= 0. or abs(actual) < abs(desired)))
    if lac.active and CS.vEgo > MIN_SPEED and short and abs(output) >= FULL_TORQUE and not CS.steeringPressed:
      self.full_time += DT_CTRL
    else:
      self.full_time = 0.
    return self.full_time >= FULL_TORQUE_TIME and self.hands_off_time >= HANDS_OFF_TIME
