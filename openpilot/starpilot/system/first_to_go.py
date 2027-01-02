"""Which programs the kernel ends first when memory runs out: none that drives, and not the comma's own screen.

Left alone it takes the largest, and that is the driving model or the screen.
"""
from __future__ import annotations

from openpilot.common.swaglog import cloudlog

WEIGHTS = {'navtilesd': 700, 'drive_server': 600, 'spotifyd': 600, 'usage_stats': 600, 'companion_uplink': 500, 'replay_owner': 500,
           'map_snapshot_operations': 500, 'pine_rear': 400, 'galaxy': 400, 'galaxy_phone': 400, 'updated': 400, 'uploader': 400, 'galaxy_hotspot': 300,
           'starportd': 200}
PINE = 800  # the reader of the 3D view: large, and its view goes on without it


def offer(weight: int) -> None:
  """This process, and what it starts later."""
  if weight <= 0:
    return
  try:
    with open("/proc/self/oom_score_adj", "w") as score:
      score.write(str(weight))
  except OSError as error:
    cloudlog.warning(f"memory: order not set: {error}")


def offer_named(name: str) -> None:
  offer(WEIGHTS.get(name, 0))
