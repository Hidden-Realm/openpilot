"""What selfdrived and card know at the moment lane keep or cruise was refused. Only read, never changed."""
from __future__ import annotations

from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.selfdrived.events import EVENT_NAME
from openpilot.starpilot import trouble

NOT_ALWAYS_THERE = ('alertDebug', 'lateralManeuverPlan', 'laneChangeAssistWire', 'starpilotLongitudinalPlan')
# These are what the driver did, or end by themselves with what the driver did
ORDINARY = ('physical_toggle', 'configured_toggle', 'cruise_unavailable', 'cancel_press', 'settings_disabled')


def selfdrive_state(owner) -> dict:
  sm = owner.sm
  CS, intent, axis, native = owner.CS_prev, owner.aol_last_intent, owner.aol_axis_decision, getattr(owner, 'aol_decision_native', None)
  found: dict = {
    'mph': round(float(CS.vEgo) * 2.237), 'gear': str(CS.gearShifter), 'brake': bool(CS.brakePressed), 'can_ok': bool(CS.canValid),
    'cruise_fault': bool(CS.accFaulted), 'steer_fault': [bool(CS.steerFaultTemporary), bool(CS.steerFaultPermanent)],
    'events': [str(EVENT_NAME.get(name, name)) for name in owner.events.names],
    'axis': {'why': getattr(owner, 'aol_fault_reason', ''), 'lost': bool(owner.aol_authority_lost),
             'held_back': bool(getattr(owner, 'aol_availability_long_inhibit', False)), 'wants': bool(axis.desired_lateral),
             'has': bool(axis.lateral_active), 'answered': bool(axis.native_acknowledged)},
    'asked': None if intent is None else {'latch': bool(intent.allowedLatch), 'armed': bool(intent.lateralArmed), 'paused': bool(intent.pauseLateral)},
    'panda': [{'mode': [str(panda.safetyModel), int(panda.safetyParam)], 'allowed': bool(panda.controlsAllowed),
               'rx_bad': bool(panda.safetyRxChecksInvalid), 'faults': [str(fault) for fault in panda.faults],
               'heartbeat_lost': bool(panda.heartbeatLost)} for panda in sm['pandaStates']],
    'native': None if native is None else {'ok': bool(native.compatible), 'asked': bool(native.requestedLateral), 'allowed': bool(native.lateralAllowed),
                                          'same': str(native.axisSessionId) == str(owner.aol_session_id)},
    'driver': {'lockout': bool(sm['driverMonitoringState'].lockout), 'until_restart': bool(sm['driverMonitoringState'].lockoutUntilRestart)},
    'device': {'memory': int(sm['deviceState'].memoryUsagePercent), 'hottest': round(float(sm['deviceState'].maxTempC)),
               'started': bool(sm['deviceState'].started)},
    'stopped': sorted(owner.manager_process_failures()),
    'quiet': [name for name, alive in sm.alive.items() if not alive and name not in NOT_ALWAYS_THERE],
    'bad': [name for name, valid in sm.valid.items() if not valid and name not in NOT_ALWAYS_THERE],
  }
  return found


class LetGo:
  """In card: why lane keep's switch went off when it was not the driver who turned it off."""

  def __init__(self):
    self.count = 0

  def update(self, intent, feedback, CS) -> None:
    count = getattr(intent, 'latch_clear_count', 0)
    if count == self.count:
      return
    self.count = count
    if intent.latch_clear_reason in ORDINARY:
      return
    try:
      trouble.note('Lane keep let go', why=intent.latch_clear_reason, mph=round(float(CS.vEgo) * 2.237), main=bool(CS.cruiseState.available),
                   can_ok=bool(CS.canValid), cruise_fault=bool(CS.accFaulted), steer_fault=[bool(CS.steerFaultTemporary), bool(CS.steerFaultPermanent)],
                   feedback={name: bool(getattr(feedback, name, False)) for name in ('failed', 'paused', 'awaiting', 'qualified', 'pending_event')})
    except Exception:  # this only looks
      cloudlog.exception('lane keep let go')
