from opendbc.car.honda.stock_aol import qualified
from openpilot.cereal import log
from openpilot.selfdrive.selfdrived.events import EVENTS, ET
from openpilot.starpilot.car.honda.aol import manual_integra
from openpilot.starpilot.car.honda.hands_on import cruise_off_alert


def event_rules(cp) -> dict:
  if not qualified(cp, marked_only=True):
    return {}
  names = (log.OnroadEvent.EventName.cruiseDisabled, log.OnroadEvent.EventName.speedTooLow)
  rules = {name: {ET.USER_DISABLE: EVENTS[name][ET.IMMEDIATE_DISABLE]} for name in names}
  if manual_integra(cp):
    # Lane keep stays on without cruise, so "take control immediately" was wrong
    cruise_off = log.OnroadEvent.EventName.cruiseDisabled
    rules[cruise_off] = {ET.USER_DISABLE: cruise_off_alert(EVENTS[cruise_off][ET.IMMEDIATE_DISABLE])}
  return rules
