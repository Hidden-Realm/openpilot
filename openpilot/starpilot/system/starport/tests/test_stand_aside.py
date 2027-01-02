"""Another phone uses the car's screen as well, for example with CarPlay. Ours must not take it away from it."""
from __future__ import annotations

import json
import socket

import pytest

from openpilot.starpilot.system.starport import bootstrap as bs, identity as identity_store, supervisor
from openpilot.starpilot.system.starport.session import PeerRequestedStop
from openpilot.starpilot.system.starport.tests.test_starport import identity as identity, make_supervisor

CAR = "AA:BB:CC:DD:EE:01"
CHOSE_OTHER, FAULT = PeerRequestedStop("Head unit ended projection (reason 1)", 1), PeerRequestedStop("Head unit ended projection (reason 2)", 2)
CARPLAY = bs.ShownElsewhere("wifi_start", "the car shows something else", True)


@pytest.fixture
def play(identity, tmp_path, monkeypatch):
  """Runs a session: what each attempt ends with (after some seconds, shown or not), and what happens at which time."""
  sup, _ = make_supervisor(identity, tmp_path, monkeypatch, lambda *a, **k: socket.socketpair()[0])

  def run(ends, events=(), shared=False, until=1000.0):
    now, attempts, todo = [0.0], [], sorted(events, key=lambda event: event[0])
    sup.config.update(connection="wireless", shared_screen_cache={CAR: True} if shared else {})

    def wait(seconds):
      end = now[0] + seconds
      while todo and todo[0][0] <= end:
        now[0], what = todo.pop(0)
        what(sup)
      now[0] = end
      if now[0] >= until:
        raise supervisor.Cancelled()

    def attempt(_):
      attempts.append((round(now[0]), sup._aside and not sup._invited))
      if len(attempts) > len(ends):
        raise supervisor.Cancelled()
      took, shown, error = ends[len(attempts) - 1]
      sup._attempt_frames = 5 if shown else 0
      wait(took)
      raise error
    monkeypatch.setattr(supervisor.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(sup, "_lease", supervisor.NoLease)
    monkeypatch.setattr(sup, "_wait", wait)
    monkeypatch.setattr(sup, "_attempt", attempt)
    sup._run(1)
    return attempts
  run.sup = sup
  return run


def page(sup):
  sup._hfp_connected(CAR)


def test_a_car_that_shows_another_phone_is_left_alone_until_it_asks(play):
  # 50 s of "projection already started", then once every five minutes, until the driver picks Android Auto
  attempts = play([(50, False, CARPLAY), (6, False, CARPLAY), (100, True, FAULT)], [(400, page)])
  assert [at for at, _ in attempts] == [0, 350, 400, 510]
  assert [once for _, once in attempts] == [False, True, False, False]
  assert json.loads(identity_store.CONFIG_PATH.read_text())["shared_screen_cache"] == {CAR: True}


def test_choosing_something_else_is_respected_and_choosing_us_again_is_quick(play):
  # the car opens its own hands-free again right after: that is nobody's wish
  attempts = play([(200, True, CHOSE_OTHER), (30, True, CHOSE_OTHER)], [(203, page), (240, page)], shared=True)
  assert attempts == [(0, False), (240, False), (570, True)]


def test_connect_brings_it_back_at_once(play):
  play.sup._projection_enabled = lambda: True
  play.sup._adapter_choice_needed = lambda: False
  alive = type("T", (), {"is_alive": lambda self: True})()

  def connect(sup):
    sup._thread = alive
    sup.start()
  attempts = play([(200, True, CHOSE_OTHER)], [(215, connect)], shared=True)
  assert attempts == [(0, False), (215, False)]


def test_after_an_invitation_it_tries_more_than_once(play):
  broken = RuntimeError("no channel")
  attempts = play([(200, True, CHOSE_OTHER), (1, False, broken), (1, False, broken), (1, False, broken)], [(240, page)], shared=True)
  assert [round(at) for at, _ in attempts][:4] == [0, 240, 241, 242]
  assert attempts[4][0] > 540 and attempts[4][1]


@pytest.mark.parametrize(("shared", "error"), ((False, CHOSE_OTHER), (True, FAULT)))
def test_a_head_unit_that_stops_by_itself_is_asked_again_soon(play, shared, error):
  assert play([(200, True, error)], shared=shared) == [(0, False), (210, False)]


def refused(*statuses, once=False):
  boot = bs.WirelessBootstrap(None, lambda *a, **k: None, once=once)
  for status in statuses:
    boot.refusals.append(status)
    if boot.shown_elsewhere():
      return True
  return False


def test_when_the_car_means_it():
  assert refused(*[-4] * 10)
  assert not refused(*[-4] * 9) and not refused(*[-6] * 30)
  assert not refused(*[-4] * 9, -6, *[-4] * 9)  # it becomes ready
  assert refused(-6, once=True)


def test_the_car_s_address_is_not_in_a_report(play):
  from openpilot.starpilot.system.starport.compat_report import shareable_config
  assert CAR not in json.dumps(shareable_config({**play.sup.config, "shared_screen_cache": {CAR: True}})["shared_screen_cache"])


def asked(statuses, **options):
  """A car that answers every request with the next of these, without an endpoint."""
  phone, car = socket.socketpair()
  events, todo = [], list(statuses)
  boot = bs.WirelessBootstrap(phone, lambda name, **values: events.append(name), stage_timeout=0.3, start_request_delay=0.01, initial_kick_delay=0.01,
                              **options)
  send = boot.send

  def answered(message, payload=b""):
    send(message, payload)
    if message == bs.WIFI_START_REQUEST and todo:
      car.sendall(bs.encode_frame(bs.WIFI_START_RESPONSE, bs.field(3, todo.pop(0) & 0xFFFFFFFFFFFFFFFF)))
  boot.send = answered
  try:
    with pytest.raises(bs.BootstrapTimeout) as failure:
      boot.run(lambda _: None)
  finally:
    phone.close()
    car.close()
  return failure.value, len(boot.refusals)


def test_over_the_wire():
  error, asks = asked([-4] * 30)
  assert isinstance(error, bs.ShownElsewhere) and error.other_phone and asks == 10
  error, asks = asked([-6] * 30, once=True)
  assert isinstance(error, bs.ShownElsewhere) and not error.other_phone and asks == 1
  error, asks = asked([-6] * 30)
  assert not isinstance(error, bs.ShownElsewhere) and asks > 10
