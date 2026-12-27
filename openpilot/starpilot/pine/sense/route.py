"""The part of the route that lies around the car, for the 3D view.

StarPilot's navigation publishes the whole route in degrees. Here it becomes meters on the same ground the map is matched on, so that
it goes wherever the map goes, and the view gets the next few hundred meters of it: once for each piece, and
with every report where the car is on it.
"""

from __future__ import annotations

import math

import numpy as np

from openpilot.starpilot.navigation.road_tiles import DATA_ZOOM, meters_per_tile
from openpilot.starpilot.navigation.wire import navigation_state

FRESH_NS = 3_000_000_000
BEHIND, AHEAD = 40.0, 420.0  # m of it that are sent
AGAIN = 120.0  # m driven after which the next piece is sent
AWAY = 45.0  # m from the car the route may begin
RESEND = 2.0  # s
GONE = {"id": 0}  # there was one, and it holds no more


def on_ground(degrees: np.ndarray, anchor: tuple[float, float]) -> np.ndarray:
  """Meters east and north of ``anchor``; ``degrees`` are pairs of latitude and longitude."""
  n = float(1 << DATA_ZOOM)

  def tiles(latitude, longitude):
    sine = np.sin(np.radians(latitude))
    return (longitude + 180.0) / 360.0 * n, (0.5 - np.log((1.0 + sine) / (1.0 - sine)) / (4.0 * math.pi)) * n
  (x, y), (ax, ay), scale = tiles(degrees[:, 0], degrees[:, 1]), tiles(*anchor), meters_per_tile(anchor[0])
  return np.stack(((x - ax) * scale, (ay - y) * scale), axis=1)


class RouteAhead:
  def __init__(self):
    self._degrees = np.empty((0, 2))
    self._stamp = 0
    self._until = 0
    self._next = math.nan  # m to the next turn
    self._anchor: tuple[float, float] | None = None
    self._points = np.empty((0, 2))
    self._along = np.empty(0)
    self._id = 0
    self._piece: tuple[float, list] | None = None
    self._sent_at = -1e9

  def read(self, envelope, stamp: int, valid: bool) -> None:
    """A message of the navigation."""
    if stamp == self._stamp:
      return
    self._stamp = stamp
    state = navigation_state(envelope) if valid else None
    if state is None or not state.enabled or state.status != "guiding" or len(state.route) < 2:
      self._until = 0
      return
    self._until = int(state.frameMonoTime) + FRESH_NS
    degrees = np.array([(point.latitude, point.longitude) for point in state.route])
    if degrees.shape != self._degrees.shape or (degrees != self._degrees).any():
      self._degrees, self._anchor = degrees if np.isfinite(degrees).all() and abs(degrees[:, 0]).max() < 84 else np.empty((0, 2)), None
    self._next = float(state.instruction.distanceMeters)

  def again(self) -> None:
    """The last report did not get through."""
    self._sent_at = -1e9

  def report(self, roads, now_ns: int, now: float) -> dict | None:
    """``roads`` is the RoadMap, which knows where the car is. None without a route here."""
    if now_ns > self._until or len(self._degrees) < 2:
      # Another one is being looked for, or the car has arrived. The old one goes at once and not when nothing is heard any more.
      return dict(GONE) if self._id else None
    if roads.anchor is None or not roads.placed:
      return None
    if roads.anchor != self._anchor:
      self._anchor, self._piece = roads.anchor, None
      points = on_ground(self._degrees, self._anchor)
      steps = np.hypot(*np.diff(points, axis=0).T)
      points = points[np.append(True, steps > 0.05)]
      self._points, self._along = points, np.append(0.0, np.cumsum(np.hypot(*np.diff(points, axis=0).T)))
      if len(points) < 2:
        return None
    x, y, heading = roads.pose()
    start, step = self._points[:-1], np.diff(self._points, axis=0)
    size = np.maximum(np.hypot(step[:, 0], step[:, 1]), 1e-6)
    off = np.array((x, y)) - start
    along = np.clip((off * step).sum(axis=1) / size, 0.0, size)
    apart = np.hypot(*(off - step * (along / size)[:, None]).T)
    # Where it passes the same place twice, the direction tells which of the two this is.
    wrong = 1.0 - (step @ (math.cos(heading), math.sin(heading))) / size
    best = int((apart + 12.0 * wrong).argmin())
    if apart[best] > AWAY:
      return dict(GONE)  # driven away from it
    place = float(self._along[best] + along[best])
    if self._piece is None or not 0 <= place - self._piece[0] < AGAIN:
      first, last = np.searchsorted(self._along, (place - BEHIND, place + AHEAD))
      # Its two ends, cut where they are.
      ends = [np.array([np.interp(at, self._along, self._points[:, axis]) for axis in (0, 1)]) for at in (max(place - BEHIND, 0.0),
                                                                                                         min(place + AHEAD, self._along[-1]))]
      piece = np.vstack((ends[0], self._points[first:last], ends[1]))
      self._id += 1
      self._piece, self._sent_at = (place, np.round(piece * 10).astype(int).reshape(-1).tolist()), -1e9
    result = {"id": self._id, "at": [round(x, 2), round(y, 2), round(heading, 4)], "map": roads.state == "green"}
    if math.isfinite(self._next):
      result["next"] = round(self._next)
    if place + AHEAD > self._along[-1]:
      result["end"] = True
    if now - self._sent_at > RESEND:
      self._sent_at, result["p"] = now, self._piece[1]
    return result
