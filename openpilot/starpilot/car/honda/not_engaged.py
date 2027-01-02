"""Says why the manual Integra does not steer or drive although its driver asked for it.

Lane keep starts with the cruise button, without an ordinary engagement, so nothing told of what kept it from starting. And
when cruise comes on while openpilot may not engage, openpilot presses cancel: from the seat, a button that does nothing.
This decides nothing about steering; it only looks and tells.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable

from opendbc.car.structs import car
from openpilot.cereal import log
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.selfdrived.events import Alert, ET, EVENT_NAME, Priority
from openpilot.starpilot.aol.intent import AOL_TOGGLE
from openpilot.starpilot.aol.panda_faults import blocking_fault_list
from openpilot.starpilot import trouble
from openpilot.starpilot.car.honda.aol import manual_integra
from openpilot.starpilot.car.honda.hiccup import Hiccup

ALERT_TYPE = 'integraNotEngaged/warning'
SAME_PRESS = 0.3  # s between cruise going off and its button, for both to be one press
RED_TYPE = 'cruiseDisabled/userDisable'
WAIT = 1.0  # s in which a button may still do what it should
SHOWN = 6.0  # s
MOVING = 2.0  # m/s; nothing steers at a standstill
ANSWER = 0.7  # s in which the car turns its cruise on once the button is let go. It takes 0.04.
STEPS = 24  # of what happened last, kept to explain what then did not

Name = log.OnroadEvent.EventName
CRUISE_BUTTONS = ('setCruise', 'decelCruise', 'resumeCruise', 'accelCruise')  # by name: the messages' own values do not work in a set
# These are over at once, or are what the driver did.
PASSING = (Name.buttonCancel, Name.wrongCarMode, Name.selfdriveInitializing)
# They keep cruise from starting but not lane keep.
ONLY_CRUISE = (Name.pedalPressed, Name.seatbeltNotLatched, Name.doorOpen, Name.resumeBlocked, Name.belowEngageSpeed, Name.parkBrake,
               Name.radarFault, Name.radarTempUnavailable)
GENERIC = ('openpilot unavailable', 'take control immediately')
CAR_TITLE = 'Cruise Is Still Off'


def said(rule, args) -> str:
  """What a no-entry rule tells, without the part they all have in common. The comma four has its two lines swapped."""
  try:
    alert = rule if isinstance(rule, Alert) else rule(*args)
  except Exception:
    return ''
  return ': '.join(text for text in (alert.alert_text_1, alert.alert_text_2) if text and text.lower() not in GENERIC)


def mismatch(CP, sm) -> str:
  """'Controls Mismatch' stands for several things, and only one of them needs a restart."""
  for panda in sm['pandaStates']:
    if blocking_fault_list(panda.faults, CP):
      return f"Safety chip fault: {', '.join(str(fault) for fault in panda.faults if blocking_fault_list([fault], CP))}. Restart the comma"
    if panda.safetyRxChecksInvalid:
      return 'Messages from the car are missing'
  return ''


def reasons(events, args, *, lane: bool) -> list[str]:
  """What stands in the way now, in words."""
  found = []
  for name in events.names:
    rules = events.event_rules.get(name, {})
    # what makes steering stop also keeps it from starting, and not all of it has words for that
    rule = rules.get(ET.NO_ENTRY) or rules.get(ET.SOFT_DISABLE)
    if rule is None or name in PASSING or lane and name in ONLY_CRUISE:
      continue
    text = ''
    if name == Name.controlsMismatch:
      try:
        text = mismatch(args[0], args[2])
      except Exception:
        cloudlog.exception('integra_mismatch')
    text = text or said(rule, args) or str(EVENT_NAME.get(name, name))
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
    self._pressed_off: float | None = None  # when the cruise button was used while cruise was off
    self._held = False
    self._off_at = -100.0  # when cruise went off, which the car tells some hundredths of a second before or after its button
    self._red: Alert | None = None  # the alarm about that, until it is clear whether the driver did it
    self._main_was_off = False  # already before this moment: the press that turns cruise off is not one that asks for it
    self._presses = 0  # of it, without an answer
    self._past: deque[tuple[float, str]] = deque(maxlen=STEPS)
    self._seen: tuple | None = None
    self._hiccup = Hiccup()
    self.state: Callable[[], dict] = dict  # what else is worth keeping when something was refused

  def update(self, CP, CS, samples: Iterable, *, intent, lateral_active: bool, enabled: bool, events, args, now: float) -> Alert | None:
    if not self.enabled:
      return None
    pressed = {str(event.type) for sample in (samples or (CS,)) for event in sample.buttonEvents}
    self._wish(CS, pressed, intent, now)
    if CS.cruiseState.available:
      self._main_was_off, self._off_at = False, now
    if 'mainCruise' in pressed:
      self._pressed_main = now
      self._missing, self._told_lane, self._asked = None, False, None
    self._follow(CS, pressed, lateral_active, enabled, events, now)
    self._lane(CS, lateral_active, events, args, now)
    self._cruise(CP, CS, pressed, enabled, events, args, now)
    self._main_button(CS, samples, now)
    if (lateral_active and (enabled or self._asked is None and not self._about_cruise) or now >= self._until or
        CS.cruiseState.available == self._about_the_car):
      self._alert = None
    return self._alert

  def _follow(self, CS, pressed: set, lateral_active: bool, enabled: bool, events, now: float) -> None:
    """The last steps before a refusal tell more than the refusal."""
    seen = (bool(CS.cruiseState.available), bool(CS.cruiseState.enabled), bool(lateral_active), bool(enabled), bool(CS.canValid),
            bool(CS.accFaulted), bool(CS.steerFaultTemporary or CS.steerFaultPermanent))
    if pressed:
      self._past.append((now, 'button ' + ' '.join(sorted(pressed))))
    if seen != self._seen:
      names = ('main', 'cruise', 'steers', 'engaged', 'can', 'cruise fault', 'steering fault')
      before = self._seen or (None,) * len(seen)
      changed = ', '.join(f'{name} {"on" if new else "off"}' for name, old, new in zip(names, before, seen, strict=True) if old != new)
      # Turned by hand at walking speed the steering reports a fault many times a second. Only the first and the last one are kept.
      if changed.startswith(names[-1]) and len(self._past) > 2 and all(what.startswith(names[-1]) for _, what in list(self._past)[-2:]):
        self._past.pop()
      self._past.append((now, changed))
      self._seen = seen

  def _main_button(self, CS, samples: Iterable, now: float) -> None:
    """The car itself turns its cruise on. When it does not, nothing that openpilot could start has begun."""
    if CS.cruiseState.available:
      self._pressed_off, self._held, self._presses = None, False, 0
      return
    for sample in (samples or (CS,)):
      for event in sample.buttonEvents:
        if str(event.type) != 'mainCruise':
          continue
        if event.pressed and self._main_was_off and now - self._off_at > SAME_PRESS:
          self._held, self._pressed_off = True, now
        elif not event.pressed:
          self._held = False
          if self._pressed_off is not None:
            self._pressed_off = now
    self._main_was_off = True
    if self._pressed_off is not None and not self._held and now - self._pressed_off >= ANSWER:
      self._pressed_off = None
      self._presses += 1
      why = 'The car reports a cruise fault' if CS.accFaulted else 'openpilot gets no messages from the car' if not CS.canValid else \
            'The car did not turn it on. Press it again' if self._presses == 1 else 'The car keeps it off. Restart the car once stopped'
      self._tell(CAR_TITLE, [why], now)

  def calm(self, alerts: list[Alert], CS, lateral_active: bool, now: float) -> list[Alert]:
    """The driver's own press of the cruise button needs no alarm, and one would cover what comes after it for four seconds."""
    if self.enabled:
      alerts = self._hiccup.calm(alerts, lateral_active, now)
    red = next((alert for alert in alerts if alert.alert_type == RED_TYPE and alert.alert_status == log.SelfdriveState.AlertStatus.critical), None)
    if not self.enabled or CS.cruiseState.available or CS.accFaulted:
      self._red = None
      return alerts
    if now - self._pressed_main > WAIT:
      self._red = red or (self._red if now - self._off_at <= SAME_PRESS else None)
      return alerts
    if red is None and self._red is not None and now - self._off_at <= 2 * SAME_PRESS:
      alerts = [*alerts, self._red]  # the button came after it: this takes its place
    self._red = None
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

  @property
  def _about_the_car(self) -> bool:
    return self._alert is not None and self._alert.alert_text_1 == CAR_TITLE

  def _wish(self, CS, pressed: set, intent, now: float) -> None:
    settings, main = self.settings, bool(CS.cruiseState.available)
    if settings is None or not settings.enabled or not main:
      self._wished = self._latched = self._told_lane = False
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
    try:
      more = self.state()
    except Exception as error:  # what is told must not depend on what is kept
      cloudlog.exception('integra_not_engaged')
      more = {'state': repr(error)}
    trouble.note(title, why=why, before=[f'{now - when:.2f} s: {step}' for when, step in self._past], **more)
    self._alert = Alert(title, why[0], log.SelfdriveState.AlertStatus.userPrompt, log.SelfdriveState.AlertSize.mid, Priority.HIGH,
                        car.CarControl.HUDControl.VisualAlert.none, log.SelfdriveState.AudibleAlert.prompt, .1)
    self._alert.alert_type, self._alert.event_type = ALERT_TYPE, ET.PERMANENT
    self._until = now + SHOWN
