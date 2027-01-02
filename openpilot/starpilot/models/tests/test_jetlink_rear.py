"""The rear camera's interface beside Jetlink's on the cable: it comes and goes only while parked, and the link never goes without for it."""

from types import SimpleNamespace

import pytest

from jetlink.comma import gadget, owner


@pytest.fixture
def made(monkeypatch, tmp_path):
  """An owner whose gadget is only counted: what it asks the script for, and what that answers."""
  calls, answers = [], {"rear": True, "plain": True}
  wanted = SimpleNamespace(rear=False)

  def build(ios, rear=False):
    calls.append("ios" if ios else "rear" if rear else "plain")
    return answers["rear" if rear else "plain"]
  for name, value in (("setup_gadget", build), ("other_gadget", lambda: None), ("bound_udc", lambda: ""), ("link_configured", lambda: True),
                      ("built_for_ios", lambda: False), ("built_for_rear", lambda: False), ("rear_wanted", lambda: wanted.rear),
                      ("STATUS", tmp_path / "status.json"), ("LENDER_STATUS", tmp_path / "lender")):
    monkeypatch.setattr(gadget, name, value)
  settings = SimpleNamespace(mode=lambda: "usb", offroad=lambda: True, marks=dict)
  one = owner.Owner((), settings=settings, chestnut_ids=())
  one.lender = SimpleNamespace(lent=False, listening=True)
  monkeypatch.setattr(one, "close_link", lambda: setattr(one, "transport", None))
  monkeypatch.setattr(one, "publish", lambda: None)
  return one, calls, answers, wanted


def test_switched_off_everything_is_as_jetlink_has_it(made):
  one, calls, _, _ = made
  assert not one.switch_mode(offroad=True, ios=False) and calls == []
  assert one.build(False) and calls == ["plain"]
  assert one.build(True) and calls[-1] == "ios"


def test_it_is_built_only_while_parked_and_while_nobody_uses_the_link(made):
  one, calls, _, wanted = made
  one.switch_mode(offroad=True, ios=False)
  wanted.rear = True
  assert not one.switch_mode(offroad=False, ios=False)
  one.lender.lent = True
  assert not one.switch_mode(offroad=True, ios=False)
  assert calls == []
  one.lender.lent = False
  assert one.switch_mode(offroad=True, ios=False) and calls == ["rear"] and one.built_rear
  assert not one.switch_mode(offroad=True, ios=False)  # and then it stays
  wanted.rear = False
  assert not one.switch_mode(offroad=False, ios=False)
  assert one.switch_mode(offroad=True, ios=False) and calls == ["rear", "plain"] and not one.built_rear


def test_an_iphone_never_gets_it(made):
  one, calls, _, wanted = made
  wanted.rear = True
  assert one.build(True) and calls == ["ios"] and not one.built_rear


def test_a_comma_that_cannot_build_it_has_the_link_without(made):
  one, calls, answers, wanted = made
  wanted.rear, answers["rear"] = True, False
  assert one.build(False)
  assert calls == ["rear", "plain"] and one.rear_refused and not one.built_rear
  assert not one.switch_mode(offroad=True, ios=False) and len(calls) == 2  # it does not try for ever
  wanted.rear = False
  one.switch_mode(offroad=True, ios=False)
  wanted.rear, answers["rear"] = True, True
  assert one.switch_mode(offroad=True, ios=False) and one.built_rear  # switched off and on again: once more


def test_a_controller_that_does_not_take_it_gets_the_one_without_also_on_the_road(made):
  one, calls, _, wanted = made
  wanted.rear = True
  one.switch_mode(offroad=True, ios=False)
  assert one.built_rear or one.switch_mode(offroad=True, ios=False)
  for _ in range(owner.REAR_TRIES):
    one._open_failed()
  assert one.rear_refused
  assert one.switch_mode(offroad=False, ios=False) and calls[-1] == "plain" and not one.built_rear
