"""The first moment after the manual Integra's lane keep was asked for.

Card takes the press, selfdrived answers it a cycle later and the panda up to a tenth of a second after that. Each of them is
a process of its own. When selfdrived was a hundredth of a second late, its answer to the moment before the press, with cruise
still off, was taken for a refusal, and the press was lost. The same when a message came late just then. So for a short while the
press only waits for its answer. Nothing is permitted by that: it ends with any fault but late messages, during which
selfdrived does not steer itself, selfdrived still checks all that speaks against steering, and the panda keeps its own time
limit.
"""
from __future__ import annotations

from openpilot.starpilot.aol.transport_pause_conditions import HOST_SOURCE_AVAILABILITY_EVENTS

WAIT_NS = 500_000_000  # the panda forgets a press that openpilot did not take up after 0.3 s


class Arming:
  def __init__(self, cp):
    from openpilot.starpilot.car.honda.aol import manual_integra
    try:
      self.enabled = cp.brand == 'honda' and manual_integra(cp)
    except (AttributeError, IndexError, TypeError, ValueError):
      self.enabled = False
    self.latched = True  # until it was seen off
    self.since_ns = 0

  def update(self, sm, cs, *, latched: bool, now_ns: int) -> bool:
    """Whether a press still waits for its first answer."""
    if not self.enabled:
      return False
    if latched and not self.latched:
      self.since_ns = now_ns
    self.latched = bool(latched)
    if (not latched or not 0 <= now_ns - self.since_ns <= WAIT_NS or sm['aolAxisState'].lateralActive or
        str(sm['aolAxisState'].faultReason) not in ('none', 'availabilityPause') or any(event.immediateDisable or event.softDisable and
          event.name not in HOST_SOURCE_AVAILABILITY_EVENTS for event in sm['onroadEvents']) or
        not cs.canValid or cs.canTimeout or not cs.cruiseState.available or cs.accFaulted or cs.steerFaultTemporary or cs.steerFaultPermanent):
      self.since_ns = 0
    return self.since_ns > 0
