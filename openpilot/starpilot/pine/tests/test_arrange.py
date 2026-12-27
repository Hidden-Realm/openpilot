"""The layout while the 3D view is shown: the arc hangs from the top and nothing is under or over it."""
import copy

import pytest

from openpilot.starpilot.pine.arrange import BORDER, UNDER, arc_place, arranged, boxes, meets, pill_place
from openpilot.starpilot.system.starport.projection_layout import default_layout_for_viewport, projection_customization
from openpilot.starpilot.ui.onroad_customization import default_document

VIEWPORTS = [(1920, 1080), (1860, 1240), (2880, 1080), (1860, 1116)]


def layout(viewport, **changes):
  document = default_layout_for_viewport(viewport)
  for key, values in changes.items():
    document["widgets"][key].update(values)
  return projection_customization(document, default_document())


@pytest.mark.parametrize("viewport", VIEWPORTS)
def test_nothing_covers_the_arc_and_the_saved_layout_stays(viewport):
  saved = layout(viewport, clock={"enabled": True}, driving_mode_descriptions={"enabled": True})
  before = copy.deepcopy(saved)
  result = arranged(saved, viewport)
  assert saved == before
  placed, arc = boxes(result, viewport), arc_place(viewport)[3]
  assert arc[1] == BORDER and arc[1] + arc[3] < 0.25 * viewport[1] and arc[0] + arc[2] / 2 == pytest.approx(viewport[0] / 2)
  assert not any(meets(box, arc) for key, box in placed.items() if key not in (*UNDER, "current_speed"))
  assert 90 < placed["current_speed"][0] < 120 and placed["current_speed"][1] == boxes(saved, viewport)["current_speed"][1]
  sign, speed = placed["cruise_limits"], placed["current_speed"]
  assert sign[1] > speed[1] + 230 and not meets(sign, placed["cem_gauge"])  # under it, and above the gauge
  for key in ("steering_wheel", "driver_monitor", "following_distance", "cem_gauge"):
    assert placed[key] == boxes(saved, viewport)[key]
  card = placed["nav_card"]
  assert card[1] > 0.5 * viewport[1] and card[1] + card[3] < viewport[1] - 170  # clear of a street to the right, and of the map sign
  assert boxes(arranged(layout(viewport, nav_card={"y": 400}), viewport), viewport)["nav_card"][1] == 400
  assert "now_playing" not in placed and not meets(pill_place(viewport), placed["driver_monitor"])


def test_what_the_driver_placed_elsewhere_stays_there():
  viewport = 1920, 1080
  saved = layout(viewport, current_speed={"x": 1400, "y": 500})
  assert boxes(arranged(saved, viewport), viewport)["current_speed"] == boxes(saved, viewport)["current_speed"]
  without = arranged(layout(viewport, torque_bar={"enabled": False}), viewport)
  assert boxes(without, viewport)["current_speed"] == boxes(layout(viewport), viewport)["current_speed"]
