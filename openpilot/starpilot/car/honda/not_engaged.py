"""Says why the manual Integra does not steer or drive although its driver asked for it.

Lane keep starts with the cruise button, without an ordinary engagement, so nothing told of what kept it from starting. And
when cruise comes on while openpilot may not engage, openpilot presses cancel: from the seat, a button that does nothing.
This decides nothing about steering; it only looks and tells.
"""
from __future__ import annotations

from collections.abc import Iterable

from opendbc.car.structs import car
from openpilot.cereal import log
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.selfdrived.events import Alert, ET, EVENT_NAME, Priority
from openpilot.starpilot.aol.intent import AOL_TOGGLE
from openpilot.starpilot.car.honda.aol import manual_integra

ALERT_TYPE = 'integraNotEngaged/warning'
RED_TYPE = 'cruiseDisabled/userDisable'
WAIT = 1.0  # s in which a button may still do what it should
SHOWN = 6.0  # s
MOVING = 2.0  # m/s; nothing steers at a standstill

Name = log.OnroadEvent.EventName
CRUISE_BUTTONS = ('setCruise', 'decelCruise', 'resumeCruise', 'accelCruise')  # by name: the messages' own values do not work in a set
# These are over at once, or are what the driver did.
PASSING = (Name.buttonCancel, Name.wrongCarMode, Name.selfdriveInitializing)
# They keep cruise from starting but not lane keep.
ONLY_CRUISE = (Name.pedalPressed, Name.seatbeltNotLatched, Name.doorOpen, Name.resumeBlocked, Name.belowEngageSpeed, Name.parkBrake,
               Name.radarFault, Name.radarTempUnavailable)
GENERIC = 'openpilot unavailable'


def said(rule, args) -> str:
  """What a no-entry rule tells, without the part they all have in common. The comma four has its two lines swapped."""
  try:
    alert = rule if isinstance(rule, Alert) else rule(*args)
  except Exception:
    return ''
  return ': '.join(text for text in (alert.alert_text_1, alert.alert_text_2) if text and text.lower() != GENERIC)


def reasons(events, args, *, lane: bool) -> list[str]:
  """What stands in the way now, in words."""
  found = []
  for name in events.names:
    rule = events.event_rules.get(name, {}).get(ET.NO_ENTRY)
    if rule is None or name in PASSING or lane and name in ONLY_CRUISE:
      continue
    text = said(rule, args) or str(EVENT_NAME.get(name, name))
    if text not in found:
      found.append(text)
  return found


class NotEngaged:
  def __init__(self, CP, settings=None):
    self.enabled = manual_integra(CP)
    self.settings = settings
    self._wished = False  # whether the driver has lane keep on. Its latch alone does not tell: a press that was refused is forgotten.
    self._latched = False
    self._main = False
    self._pressed_main = -1e9
    self._toggled = -1e9  # when the driver last used a button that may turn it off
    self._missing: float | None = None  # since when it does not steer all the same
    self._told_lane = False
    self._asked: float | None = None  # when cruise was asked for
    self._cruise_came = False
    self._until = 0.0
    self._alert: Alert | None = None

  def update(self, CP, CS, samples: Iterable, *, intent, lateral_active: bool, enabled: bool, events, args, now: float) -> Alert | None:
    if not self.enabled:
      return None
    pressed = {str(event.type) for sample in (samples or (CS,)) for event in sample.buttonEvents}
    self._wish(CS, pressed, intent, now)
    if 'mainCruise' in pressed:
      self._pressed_main = now
      self._missing, self._told_lane, self._asked = None, False, None
    self._lane(CS, lateral_active, events, args, now)
    self._cruise(CP, CS, pressed, enabled, events, args, now)
    if lateral_active and (enabled or self._asked is None and not self._about_cruise) or now >= self._until or not CS.cruiseState.available:
      self._alert = None
    return self._alert

  def calm(self, alerts: list[Alert], CS, now: float) -> list[Alert]:
    """The driver's own press of the cruise button needs no alarm, and one would cover what comes after it for four seconds."""
    if not self.enabled or CS.cruiseState.available or CS.accFaulted or now - self._pressed_main > WAIT:
      return alerts
    return [self._off(alert) if alert.alert_type == RED_TYPE and alert.alert_status == log.SelfdriveState.AlertStatus.critical else alert
            for alert in alerts]

  @staticmethod
  def _off(red: Alert) -> Alert:
    alert = Alert('Cruise Off', 'You have control', log.SelfdriveState.AlertStatus.normal, log.SelfdriveState.AlertSize.mid, Priority.MID,
                  car.CarControl.HUDControl.VisualAlert.none, log.SelfdriveState.AudibleAlert.disengage, 1.5)
    alert.alert_type, alert.event_type = red.alert_type, red.event_type
    return alert

  @property
  def _about_cruise(self) -> bool:
    return self._alert is not None and self._alert.alert_text_1 == 'Cruise Did Not Start'

  def _wish(self, CS, pressed: set, intent, now: float) -> None:
    settings, main = self.settings, bool(CS.cruiseState.available)
    if settings is None or not settings.enabled or not main:
      self._wished = self._latched = False
    else:
      if 'lkas' in pressed or 'cancel' in pressed and AOL_TOGGLE in settings.cancel_actions:
        self._toggled = now
        self._wished = not self._latched  # on again, if it was off
      if not self._main and AOL_TOGGLE not in (settings.main_action, settings.lkas_action):
        self._wished = True  # the cruise button is lane keep's own switch
      if intent is not None:
        latched = bool(intent.allowedLatch and not intent.pauseLateral)
        if latched:
          self._wished = True
        elif self._latched and (now - self._toggled < WAIT or intent.allowedLatch):
          self._wished = False
        self._latched = latched
    self._main = main

  def _lane(self, CS, active: bool, events, args, now: float) -> None:
    should = (self._wished and CS.canValid and CS.cruiseState.available and CS.vEgo > MOVING and not CS.steerFaultTemporary and
              not CS.steerFaultPermanent and CS.gearShifter != car.CarState.GearShifter.reverse)
    if active or not should:
      self._missing = None
      self._told_lane = self._told_lane and not active
      return
    self._missing = now if self._missing is None else self._missing
    if not self._told_lane and now - self._missing >= WAIT:
      self._told_lane = True
      # The panda takes a press only while openpilot is ready for it, so it takes a new one once the way is clear.
      self._tell('Lane Keep Is Off', reasons(events, args, lane=True) or ['Turn cruise off and on again'], now)

  def _cruise(self, CP, CS, pressed: set, enabled: bool, events, args, now: float) -> None:
    if enabled or not CS.cruiseState.available or 'cancel' in pressed or CS.brakePressed:
      self._asked = None
      return
    if pressed.intersection(CRUISE_BUTTONS):  # also when it is let go, which is when cruise starts
      self._asked, self._cruise_came = now, False
    if self._asked is None:
      return
    self._cruise_came |= CS.cruiseState.enabled
    if now - self._asked >= WAIT:
      self._asked = None
      why = reasons(events, args, lane=False)
      if not why:
        why = ['Press it again'] if self._cruise_came else \
              [f'It works above {CP.minEnableSpeed * 2.237:.0f} mph'] if CS.vEgo < CP.minEnableSpeed else ['The car did not turn it on']
      self._tell('Cruise Did Not Start', why, now)

  def _tell(self, title: str, why: list[str], now: float) -> None:
    cloudlog.event('integra_not_engaged', what=title, why=why)
    self._alert = Alert(title, why[0], log.SelfdriveState.AlertStatus.userPrompt, log.SelfdriveState.AlertSize.mid, Priority.HIGH,
                        car.CarControl.HUDControl.VisualAlert.none, log.SelfdriveState.AudibleAlert.prompt, .1)
    self._alert.alert_type, self._alert.event_type = ALERT_TYPE, ET.PERMANENT
    self._until = now + SHOWN
