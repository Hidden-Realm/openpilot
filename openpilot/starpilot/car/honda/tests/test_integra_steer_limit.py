from types import SimpleNamespace

import pytest

from openpilot.starpilot.car.honda import steer_limit


def warned(monkeypatch, *, manual=True, v=15., output=1., desired=.01, actual=.008, pressed=False, active=True, frames=100):
  monkeypatch.setattr(steer_limit, 'manual_integra', lambda _: manual)
  limit = steer_limit.IntegraSteerLimit(None)
  CS, lac = SimpleNamespace(vEgo=v, steeringPressed=pressed), SimpleNamespace(active=active, output=output)
  return [limit.update(CS, lac, desired, actual) for _ in range(frames)]


@pytest.mark.parametrize('case', [{}, {'v': 7., 'desired': -.03, 'actual': -.029, 'output': -1.}, {'actual': 0.}])
def test_warns_after_sustained_full_torque(monkeypatch, case):
  result = warned(monkeypatch, **case)
  assert not any(result[:78]) and result[-1]


@pytest.mark.parametrize('case', [{'manual': False}, {'v': 4.}, {'output': .9}, {'desired': .001}, {'actual': .011},
                                  {'pressed': True}, {'active': False}, {'desired': float('nan')}])
def test_quiet(monkeypatch, case):
  assert not any(warned(monkeypatch, **case))
