"""Read-only Jetlink status for model feedback and Android Auto, polled off the drawing thread."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
import threading
import time

STALE_NS = 2_500_000_000
LATE_NS = 10_000_000_000  # and for a state that is not live
# The host's processing time for the last big-model frame (excludes USB); jetlink's runtime record does not carry it
LATENCY_RECORD = "/dev/shm/jetlink/starpilot_latency.json"
LATENCY_FRESH_S = 3.
RUNNING = {'ready': 'ready', 'joining': 'connecting', 'retrying': 'connecting'}
# progress codes (jetlink.openpilot.status.PROGRESS_CODES) while the big model is fetched or built
BUILDING = ('downloading', 'download', 'upload', 'patch', 'parse', 'convert', 'compile', 'build')


@dataclass(frozen=True)
class JetlinkStatus:
  device: str = ''
  state: str = 'off'  # off, disconnected, connected, connecting, ready, active, unavailable
  latency_ms: float | None = None
  port: str | None = None  # jetlink's port_state: 'connected' (host on the link), 'device' (plugged in), else None
  offer: bool = False  # joined in modeld and ready: it takes over by itself (jetlink_steady)
  building: bool = False  # the picked model is downloading or building
  model: str = ''  # active or selected big model name on the link
  text: str = field(default='', compare=False)  # in the driver's words: what it does, or what stands in its way
  problem: bool = field(default=False, compare=False)  # the driver can do something about it


def _write_latency(model, path) -> None:
  timings = getattr(getattr(model, "client", None), "last_timings", None)  # the big model's client while it drives
  total_us = timings[2] if isinstance(timings, (tuple, list)) and len(timings) == 3 else 0
  record = {"at": time.monotonic(), "server_ms": total_us / 1000 if type(total_us) in (int, float) and total_us > 0 else None}
  os.makedirs(os.path.dirname(path), exist_ok=True)
  tmp = f"{path}.tmp"
  with open(tmp, "w") as f:
    json.dump(record, f)
  os.replace(tmp, path)


def start_latency_writer(model, path=LATENCY_RECORD, period=1.):
  """modeld, before it goes realtime, so the thread keeps normal priority and the frame loop does no file IO."""
  def run():
    while True:
      try:
        _write_latency(model, path)
      except Exception:
        pass
      time.sleep(period)
  thread = threading.Thread(target=run, name="jetlink-latency", daemon=True)
  thread.start()
  return thread


def read_latency(path=LATENCY_RECORD) -> float | None:
  try:
    with open(path) as f:
      record = json.load(f)
    ms, at = record.get("server_ms"), record.get("at")
    fresh = type(at) in (int, float) and 0 <= time.monotonic() - at < LATENCY_FRESH_S
    return float(ms) if fresh and type(ms) in (int, float) and math.isfinite(ms) and ms > 0 else None
  except (OSError, ValueError, AttributeError):
    return None


PORT_TAKEN = 'already holds the device controller'


def in_words(status, *, peer=None, speed=None, net=None, note='') -> tuple[str, bool]:
  """(what the link does or what stands in its way, whether the driver can do something about it).

  `peer` is the phone that has dialed in, `speed` the bus speed, `net` what the cable's network setup said, `note` the
  driving model's own word on why the small one still drives."""
  phone = status.mode == 'ios'
  device = 'iPad/iPhone' if phone else 'computer'
  if status.reason:
    reason = str(status.reason)
    if PORT_TAKEN in reason:
      return 'ADB is using the USB-C port. Turn ADB off', True
    if reason == 'service stopped':
      return "The service stopped. It starts again by itself", False
    return reason[:1].upper() + reason[1:], True
  if status.active:
    return f"{getattr(status, 'active_model', None) or 'Big model'} is driving", False
  if not status.present:
    if status.port_state == 'device':
      return f'The {device} does not answer: unlock it, flip the cable', True
    return f'No {device} plugged in', True
  if speed == 'high-speed':
    return 'USB 2 connection: use a USB 3 cable', True
  progress = status.progress if isinstance(status.progress, dict) else {}
  if phone and not peer and status.running in (None, 'joining', 'retrying') and progress.get('code') not in BUILDING:
    if isinstance(net, str) and net.startswith('error'):
      return "The cable's network did not start: plug it in again", True
    return f'Open Jetlink on the {device} and keep it open', True
  if status.running == 'ready':
    return note or 'Taking over in a few seconds', False
  if not status.ready and progress.get('code') in BUILDING:
    return f"Preparing the big model: {progress.get('msg') or progress['code']}", False
  if progress.get('code') == 'model_unsupported':
    return str(progress.get('msg') or 'This big model needs a newer Jetlink'), True
  if status.running == 'retrying':
    return (note or 'Connection lost') + '. Trying again', False
  if status.ready:
    return 'Big model ready', False
  return 'Connecting', False


def words(status) -> tuple[str, bool]:
  try:
    from jetlink.comma import gadget
    record = gadget.owner_status() or {}
    modeld = gadget.read_record(gadget.MODELD) or {}
    fresh = status.running is not None
    return in_words(status, peer=record.get('peer') or gadget.link_peer(), speed=record.get('speed'), net=record.get('net'),
                    note=str(modeld.get('note') or '') if fresh else '')
  except Exception:
    return '', False


def read_status() -> JetlinkStatus:
  from openpilot.starpilot.models.jetlink_adapter import hooks, link_on
  if not link_on():
    return JetlinkStatus()  # one file read: nothing of jetlink's loads
  status = hooks().status()
  if status is None:
    return JetlinkStatus(state='unavailable', text='Jetlink could not start on this comma', problem=True)
  if not status.enabled:
    return JetlinkStatus()  # a Chestnut is fitted
  device = 'iPhone' if status.mode == 'ios' else 'Computer'
  port = status.port_state if status.port_state in ('connected', 'device') else None
  text, problem = words(status)
  raw_model = getattr(status, 'active_model', None) or getattr(status, 'model', None)
  model = raw_model if isinstance(raw_model, str) else ''
  if not status.present:
    return JetlinkStatus(device, 'disconnected', port=port, model=model, text=text, problem=problem)
  if status.active:
    return JetlinkStatus(device, 'active', read_latency(), port, model=model, text=text)
  if status.reason:
    return JetlinkStatus(device, 'unavailable', port=port, model=model, text=text, problem=problem)
  progress = status.progress if isinstance(status.progress, dict) else {}  # only while provisioning or joining
  return JetlinkStatus(device, RUNNING.get(status.running, 'ready' if status.ready else 'connected'), port=port,
                       offer=status.running == 'ready', building=not status.ready and progress.get('code') in BUILDING,
                       model=model, text=text, problem=problem)


class JetlinkStatusFeed:
  """Polls once a second only while enabled; snapshot() never does file IO."""
  def __init__(self, read=read_status, period=1.0):
    self.read, self.period = read, period
    self._lock = threading.Lock()
    self._stop = threading.Event()
    self._thread = None
    self._enabled = False
    self._status = JetlinkStatus()
    self._read_at = 0

  def set_enabled(self, enabled):
    with self._lock:
      self._enabled = enabled
      if not enabled:
        self._status = JetlinkStatus()
    if enabled and self._thread is None:
      self._thread = threading.Thread(target=self._run, name='jetlink-status', daemon=True)
      self._thread.start()

  def poll(self):
    with self._lock:
      if not self._enabled:
        return
    try:
      status = self.read()
    except Exception:
      status = JetlinkStatus(state='unavailable')
    with self._lock:
      if self._enabled:
        self._status = status
        self._read_at = time.monotonic_ns()

  def snapshot(self):
    with self._lock:
      status, read_at = self._status, self._read_at
    age = time.monotonic_ns() - read_at
    if status.state != 'off' and age > STALE_NS:
      if age < LATE_NS and status.state != 'active':
        return status  # a busy moment, not a fault: nothing in it changes that fast
      return JetlinkStatus(status.device, 'unavailable', text='Its status is late: the comma is busy')
    return status

  def _run(self):
    while not self._stop.is_set():
      self.poll()
      self._stop.wait(self.period)

  def close(self):
    self._stop.set()
    if self._thread is not None:
      self._thread.join(timeout=2)
