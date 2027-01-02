"""One message that comes some hundredths of a second late.

selfdrived then holds steering back for that moment, which the wheel does not show, and goes on. Its alarm stays for two seconds
all the same, in full screen and with its sound: at highway speed it took the driver's eyes off the road for nothing. So on the
manual Integra the alarm waits a fifth of a second. It comes when steering is not back by then, and at once when this happens
again and again. Only the alarm waits: nothing here decides about steering.
"""
from __future__ import annotations

from collections import deque

from openpilot.selfdrive.selfdrived.events import Alert, ET, EVENT_NAME
from openpilot.starpilot import trouble
from openpilot.starpilot.aol.transport_pause_conditions import HOST_SOURCE_AVAILABILITY_EVENTS

LATE = tuple(f'{EVENT_NAME[name]}/{ET.SOFT_DISABLE}' for name in HOST_SOURCE_AVAILABILITY_EVENTS)
WAIT = 0.2  # s
OFTEN, WITHIN = 3, 30.0  # so many of them within so many seconds are no accident


class Hiccup:
  def __init__(self):
    self._since: float | None = None
    self._alarms: list[Alert] = []
    self._steered = False  # before it
    self._often = False
    self._before: deque[float] = deque(maxlen=OFTEN)

  def calm(self, alerts: list[Alert], steers: bool, now: float) -> list[Alert]:
    alarms = [alert for alert in alerts if alert.alert_type in LATE]
    if self._since is None:
      if not alarms:
        self._steered = steers
        return alerts
      self._since = now
      self._before.append(now)
      self._often = len(self._before) == OFTEN and now - self._before[0] <= WITHIN
    self._alarms = alarms or self._alarms
    goes_on = not alarms and (steers or not self._steered)
    waited = now - self._since > WAIT - 0.005  # half a cycle
    if goes_on or waited and not alarms:
      trouble.note('A message came late', ms=round((now - self._since) * 1000), goes_on=goes_on)
      self._since = None
      return alerts if goes_on else [*alerts, *self._alarms]
    return alerts if waited or self._often else [alert for alert in alerts if alert.alert_type not in LATE]
