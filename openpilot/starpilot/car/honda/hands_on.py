"""The Acura's own hands-on-wheel warning, shown by the comma as well.

A manual Integra drives with the factory cruise control. Its camera wants a firm push on the wheel every
so often, warns for about 15 seconds and then turns cruise off. The comma replaces the camera's
dashboard message, so without this the driver never saw the warning.
"""
from opendbc.car.structs import car
from openpilot.cereal import log
from openpilot.selfdrive.selfdrived.events import Alert, ET, Priority

SERVICE = 'starpilotCarState'
ALERT_TYPE = 'integraHandsOn/warning'
MAX_AGE_NS = 200_000_000

AlertSize = log.SelfdriveState.AlertSize
AlertStatus = log.SelfdriveState.AlertStatus
AudibleAlert = log.SelfdriveState.AudibleAlert
VisualAlert = car.CarControl.HUDControl.VisualAlert


def warning_level(sm, car_ns: int) -> int:
  """0 = none, 1 = shown, 2 = shown and beeping. It is only sent while the car is warning."""
  if car_ns <= 0 or not sm.valid.get(SERVICE, False):
    return 0
  companion = sm[SERVICE]
  if abs(car_ns - int(companion.sourceCarStateMonoTime)) > MAX_AGE_NS:
    return 0
  return int(companion.stockHandsOnWarning)


def hands_on_alert(CP, CS, sm, car_ns: int) -> Alert | None:
  if CP.brand != 'honda' or not CS.cruiseState.enabled:
    return None
  level = warning_level(sm, car_ns)
  if not level:
    return None
  alert = Alert("Hold the Wheel", "Nudge it or cruise will turn off", AlertStatus.userPrompt, AlertSize.mid,
                Priority.MID, VisualAlert.steerRequired, AudibleAlert.promptRepeat if level > 1 else AudibleAlert.prompt, .1)
  alert.alert_type, alert.event_type = ALERT_TYPE, ET.PERMANENT
  return alert


def cruise_off_alert(red: Alert):
  """Cruise turned off by itself. Keep the red alert unless the comma is still steering."""
  def alert(CP, CS, sm, metric, soft_disable_time, personality) -> Alert:
    steering = sm.valid.get('carControl', False) and sm.alive.get('carControl', False) and sm['carControl'].latActive
    if not steering or not CS.cruiseState.available:
      return red
    hands = warning_level(sm, int(sm.logMonoTime['carControl']))
    return Alert("Cruise Is Off", "The car felt no hands. Still steering" if hands else "Still steering. Control your speed",
                 AlertStatus.userPrompt, AlertSize.mid, Priority.HIGH, VisualAlert.none, AudibleAlert.prompt, 4.)
  return alert
