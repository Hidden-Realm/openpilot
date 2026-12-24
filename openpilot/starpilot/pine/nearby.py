"""Vehicles in every lane, from the list a radarless Honda/Acura's own camera broadcasts.

The camera sends ``HUD_OBJECTS`` for the gauge cluster: up to ten vehicles, one per message, each
with a position, a heading and car or truck. Reading it needs no detector; the only cost is finding
that one address in the CAN traffic, so messages without it are skipped before they are decoded.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

ADDRESS = 0x6CD5557
CAMERA_BUS = 2
NEEDLE = ADDRESS.to_bytes(4, "little")  # as it is stored in a serialized CAN message
SLOTS = 10
EMPTY_DISTANCE = 195.0  # m, at or above this the slot is empty
STALE_SECONDS = 1.0
# The cluster draws a gentler curve than the real road, so the camera shrinks the road's own sideways
# drift much more than a vehicle's offset from the driver's lane. Measured on a 2023 Integra against the
# model: the followed car and right-lane cars 0-130 m ahead land within 0.7 m, 95% of the time.
OFFSET_SCALE = 0.83
ROAD_SCALE = 0.43
TRUCK = -7
STRAIGHT = -128
DEGREES_PER_STEP = 5.0


@dataclass(frozen=True)
class Vehicle:
  id: int
  distance: float  # m ahead
  side: float  # to the left as the camera sends it; see real_side
  heading: float | None  # radians to the left, or None when the camera gives none
  truck: bool
  lead: bool


def real_side(sent: float, road: float) -> float:
  """Meters to the left, where ``road`` is how far left the driver's lane is at that distance."""
  return road + (sent - ROAD_SCALE * road) / OFFSET_SCALE


def signed(value: int, bits: int) -> int:
  return value - (1 << bits) if value & 1 << (bits - 1) else value


def decode(data: bytes) -> tuple[int, Vehicle | None] | None:
  """(slot, vehicle or None when that slot is empty), or None for anything that is not a slot."""
  if len(data) != 8:
    return None
  slot = ((data[0] >> 2) - 1) % 16
  if slot >= SLOTS:
    return None
  number = data[1] >> 3
  distance = (data[4] << 2 | data[5] >> 6) * 0.209 - 16.9
  if number == 0 or distance >= EMPTY_DISTANCE:
    return slot, None
  side = signed((data[5] & 0x0F) << 8 | data[6], 12) * 0.1
  turn = signed(data[3], 8)
  return slot, Vehicle(number, distance, side, None if turn == STRAIGHT else math.radians(-turn * DEGREES_PER_STEP),
                       signed(data[2] >> 4, 4) == TRUCK, bool(data[2] & 0x02))


class NearbyVehicles:
  def __init__(self, *, subscribe=None, drain=None, parse=None):
    if subscribe is None or drain is None or parse is None:
      from openpilot.cereal import messaging
      subscribe = subscribe or (lambda: messaging.sub_sock("can", conflate=False))
      drain = drain or messaging.drain_sock_raw
      parse = parse or messaging.log_from_bytes
    self._socket, self._drain, self._parse = subscribe(), drain, parse
    self._slots: list[Vehicle | None] = [None] * SLOTS
    self._seen = -1e9

  @staticmethod
  def supported(cp) -> bool:
    if cp is None or cp.brand != "honda":
      return False
    from opendbc.car.honda.values import HondaFlags
    return bool(cp.flags & HondaFlags.BOSCH_RADARLESS)

  def read(self, now: float) -> list[Vehicle]:
    for raw in self._drain(self._socket):
      if raw.find(NEEDLE) < 0:
        continue
      for message in self._parse(raw).can:
        if message.address == ADDRESS and message.src == CAMERA_BUS:
          result = decode(message.dat)
          if result is not None:
            self._slots[result[0]] = result[1]
            self._seen = now
    if now - self._seen > STALE_SECONDS:
      self._slots = [None] * SLOTS
    return [vehicle for vehicle in self._slots if vehicle is not None]

  def close(self) -> None:
    self._socket = None
