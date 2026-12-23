"""The Acura's own lane keep about to turn cruise off.

It runs unseen behind openpilot and wants hands on the wheel. The car controller switches it off, so this only
shows when that did not work: the driver can still keep hands-free cruise by pressing the LKAS button.
"""
from opendbc.car.structs import car
from openpilot.cereal import log
from openpilot.selfdrive.selfdrived.events import Alert, ET, Priority

SERVICE = 'starpilotCarState'
ALERT_TYPE = 'integraLaneKeepOn/warning'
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
  alert = Alert("Press the LKAS Button", "Acura lane keep is about to end cruise", AlertStatus.userPrompt, AlertSize.mid,
                Priority.MID, VisualAlert.none, AudibleAlert.promptRepeat if level > 1 else AudibleAlert.prompt, .1)
  alert.alert_type, alert.event_type = ALERT_TYPE, ET.PERMANENT
  return alert


def cruise_off_alert(red: Alert):
  """Cruise turned off by itself. Keep the red alert unless the comma is still steering."""
  def alert(CP, CS, sm, metric, soft_disable_time, personality) -> Alert:
    steering = sm.valid.get('carControl', False) and sm.alive.get('carControl', False) and sm['carControl'].latActive
    if not steering or not CS.cruiseState.available:
      return red
    hands = warning_level(sm, int(sm.logMonoTime['carControl']))
    return Alert("Cruise Is Off", "Acura lane keep ended it. Still steering" if hands else "Still steering. Control your speed",
                 AlertStatus.userPrompt, AlertSize.mid, Priority.HIGH, VisualAlert.none, AudibleAlert.prompt, 4.)
  return alert
