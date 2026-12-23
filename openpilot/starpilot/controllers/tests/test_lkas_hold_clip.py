"""Holding the manual Integra's LKAS button bookmarks the drive and leaves one clip note."""
import os
from types import SimpleNamespace as NS

import pytest
from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR
from openpilot.cereal import messaging
from openpilot.common.hardware.hw import Paths
from openpilot.starpilot import drive_clips
from openpilot.starpilot.controllers.tests.test_native_wheel_callbacks import native_session  # noqa: F401
from openpilot.starpilot.controllers.tests.test_wheel_actions import DRIVE, NOW, Publisher, TYPE, state
from openpilot.starpilot.controllers.wheel_actions import WheelPublisher

ROUTE = '0000000b--ab12cd34ef'


def integra(manual=True):
  fingerprint = gen_empty_fingerprint()
  if not manual:
    fingerprint[0][0x1A3] = 8
  return CarInterface.get_params(CAR.ACURA_INTEGRA, fingerprint, [], False, False, False)


def hold(ui, ms):
  source, start = WheelPublisher(ui.params), NOW - ms * 1_000_000
  source.observe(ui.params, ui.CP, state(), now_ns=start - 10_000_000, drive_id=DRIVE)
  commands = [c for c in source.observe(ui.params, ui.CP, state(True, button=TYPE.lkas), now_ns=start, drive_id=DRIVE) if c[0]]
  for now in range(start + 10_000_000, NOW + 1, 10_000_000):
    commands += [c for c in source.observe(ui.params, ui.CP, state(), now_ns=now, drive_id=DRIVE) if c[0]]
  return source, commands


@pytest.fixture
def driving(native_session, monkeypatch, tmp_path):  # noqa: F811
  runtime, session, ui, _, calls = native_session
  ui.CP = integra()
  ui.params.put('CurrentRoute', ROUTE, block=True)
  monkeypatch.setattr(Paths, 'log_root', staticmethod(lambda: str(tmp_path)))
  monkeypatch.setattr(drive_clips, 'clip_folder', lambda root: os.path.join(root, 'clips'))
  (tmp_path / f'{ROUTE}--4').mkdir()

  def deliver(source, commands):
    sender = Publisher()
    source.publish(commands, ui.CP, sender, now_ns=NOW, drive_id=DRIVE, source_car_ns=NOW, source_control_ns=NOW)
    queue = [messaging.log_from_bytes(raw) for _, raw in sender.events]
    monkeypatch.setattr(runtime.messaging, 'recv_one_or_none', lambda _: queue.pop(0) if queue else None)
    session._poll_wheel(NOW)
  return NS(ui=ui, calls=calls, deliver=deliver, pending=tmp_path / 'clips/.pending')


def test_hold_bookmarks_and_notes_one_clip(driving):
  source, commands = hold(driving.ui, 1500)
  assert commands == [('LKASButtonControl', 8)]
  driving.deliver(source, commands)
  assert driving.calls == ['bookmark']
  assert len(list(driving.pending.glob('*.json'))) == 1


def test_tap_does_nothing(driving):
  assert hold(driving.ui, 900)[1] == []


@pytest.mark.parametrize('action', [0, 7])
def test_other_cars_and_assigned_buttons_keep_their_behavior(driving, action):
  if action:
    driving.ui.params.put('LKASButtonControl', action, block=True)
  else:
    driving.ui.CP = integra(manual=False)
  assert ('LKASButtonControl', 8) not in hold(driving.ui, 1500)[1]


def test_screen_or_other_bookmarks_do_not_make_clips(driving):
  driving.ui.params.put('DistanceButtonControl', 8, block=True)
  driving.deliver(WheelPublisher(driving.ui.params), [('DistanceButtonControl', 8)])
  assert driving.calls == ['bookmark'] and not driving.pending.exists()
