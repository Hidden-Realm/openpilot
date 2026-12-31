"""Walls and whatever else closes a way off, as the camera reader measures them (``sense/solid.py``): drawn as low panels, and the road ends there.

Nothing here comes from the driving model, which in a parking garage still sees a road where there is a wall.
"""

from __future__ import annotations

import math

import numpy as np

from openpilot.starpilot.pine.scene import Thing

PANEL = 1.0  # m, the length of the model
MOST = 48
SAME = 0.9, math.radians(35)  # m and turn between two reports of one panel
APPEAR, LEAVE, SETTLE = 0.30, 0.45, 0.35  # s
KEEPS = 2.5  # s without a report before they go
IN_THE_WAY = 1.3  # m from the middle of our lane
AHEAD = 2.5, 45.0  # m
THROUGH = 0.9  # m from a wall that a remembered road goes through
BEHIND = -4.0, -8.0  # m, where they fade out: they would stand between the viewer and our car
VEHICLE_ROOM = 0.7  # m around a vehicle in which no wall is drawn: it was the vehicle


class Walls:
  def __init__(self):
    self.panels = np.zeros((0, 5))  # x, y, turn, how clearly it is drawn, and whether it is still reported
    self._goal = np.zeros((0, 3))  # where the newest report has them
    self._age = 1e3
    self._end, self._closed = 40.0, 0.0

  def move(self, speed: float, turn: float, dt: float) -> None:
    self._age += dt
    if not len(self.panels):
      return
    angle = -turn * dt
    c, s = math.cos(angle), math.sin(angle)
    for held in (self.panels, self._goal):
      x, y = held[:, 0] - speed * dt, held[:, 1].copy()
      held[:, 0], held[:, 1] = c * x - s * y, s * x + c * y
      held[:, 2] += angle
    if self._age > KEEPS:
      self.panels[:, 4] = 0.0
    there = self.panels[:, 4] > 0
    self.panels[:, :3] += (self._goal - self.panels[:, :3]) * ((1 - math.exp(-dt / SETTLE)) * there)[:, None]
    self.panels[:, 3] += (there - self.panels[:, 3]) * np.where(there, 1 - math.exp(-dt / APPEAR), 1 - math.exp(-dt / LEAVE))
    keep = there | (self.panels[:, 3] > 0.02)
    self.panels, self._goal = self.panels[keep], self._goal[keep]

  def report(self, pieces, age: float, speed: float, turn: float) -> None:
    """``pieces`` are straight ones, from and to, seen ``age`` seconds ago."""
    self._age = 0.0
    c, s = math.cos(-turn * age), math.sin(-turn * age)
    fresh: list[tuple[float, float, float]] = []
    for ax, ay, bx, by in pieces:
      if not all(math.isfinite(value) for value in (ax, ay, bx, by)):
        continue
      ax, bx = ax - speed * age, bx - speed * age
      ax, ay, bx, by = c * ax - s * ay, s * ax + c * ay, c * bx - s * by, s * bx + c * by
      long = math.hypot(bx - ax, by - ay)
      count = min(max(math.ceil(long / PANEL - 0.1), 1), MOST)
      # A panel looks along x and is as long as y.
      way = math.atan2(by - ay, bx - ax) - math.pi / 2
      fresh += [(ax + (bx - ax) * at, ay + (by - ay) * at, way) for at in ((number + 0.5) / count for number in range(count))]
    fresh.sort(key=lambda one: math.hypot(one[0], one[1]))
    del fresh[MOST:]
    self.panels[:, 4] = 0.0
    free = np.ones(len(self.panels), bool)
    added = []
    for x, y, way in fresh:
      if len(free) and free.any():
        apart = np.hypot(self.panels[:, 0] - x, self.panels[:, 1] - y) + 9.0 * ~free
        number = int(apart.argmin())
        off = (way - self.panels[number, 2] + math.pi / 2) % math.pi - math.pi / 2  # either side of it looks the same
        if apart[number] < SAME[0] and abs(off) < SAME[1]:
          free[number] = False
          self.panels[number, 4] = 1.0
          self._goal[number] = x, y, self.panels[number, 2] + off
          continue
      added.append((x, y, way))
    if added:
      more = np.array(added)
      self.panels = np.concatenate((self.panels, np.column_stack((more, np.zeros(len(more)), np.ones(len(more))))))
      self._goal = np.concatenate((self._goal, more))

  def without(self, vehicles) -> None:
    """``vehicles`` are boxes (x, y, turn, length, width) of what is drawn as one."""
    for x, y, way, long, wide in vehicles if len(self.panels) else ():
      c, s = math.cos(way), math.sin(way)
      dx, dy = self.panels[:, 0] - x, self.panels[:, 1] - y
      inside = (abs(c * dx + s * dy) < long / 2 + VEHICLE_ROOM) & (abs(c * dy - s * dx) < wide / 2 + VEHICLE_ROOM)
      self.panels[inside, 4] = 0.0

  def close(self, distance: np.ndarray, middle: np.ndarray, dt: float) -> tuple[float, float]:
    """How far ahead the road along ``middle`` is closed off, and how surely, 0 to 1."""
    x, y = self.panels[:, 0], self.panels[:, 1]
    # Two at least: one alone is a pillar, and a road goes on beside it.
    across = (self.panels[:, 4] > 0) & (self.panels[:, 3] > 0.3) & (x > AHEAD[0]) & (x < AHEAD[1]) & \
             (abs(y - np.interp(x, distance, middle)) < IN_THE_WAY)
    closed = across.sum() > 1
    if closed:
      end = float(np.sort(x[across])[1])
      self._end = end if self._closed < 0.05 else self._end + (end - self._end) * (1 - math.exp(-dt / 0.3))
    self._closed += (float(closed) - self._closed) * (1 - math.exp(-dt / (0.25 if closed else 0.6)))
    return self._end, self._closed

  def across(self, x: np.ndarray, y: np.ndarray) -> bool:
    """Whether a road that is remembered along these points goes through one."""
    there = self.panels[(self.panels[:, 4] > 0) & (self.panels[:, 3] > 0.5) & (self.panels[:, 0] > 0)]
    if len(x) < 2 or len(there) < 2:
      return False
    long = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))))
    at = np.arange(0.0, min(long[-1], 80.0), 1.0)
    x, y = np.interp(at, long, x), np.interp(at, long, y)
    apart = np.hypot(there[:, 0, None] - x, there[:, 1, None] - y).min(axis=1)
    return int((apart < THROUGH).sum()) > 1

  def things(self) -> list[Thing]:
    found = []
    for x, y, way, fade, _ in self.panels.tolist():
      fade *= min(max((x - BEHIND[1]) / (BEHIND[0] - BEHIND[1]), 0.0), 1.0)
      if fade > 0.02:
        found.append(Thing("panel", x, y, yaw=way, fade=fade))
    return found
