"""Whether the car is parked. A manual car has no park gear, so gears are never asked.

Any one of these is enough:
* the comma is offroad: the ignition is off;
* the car stands still with its parking brake on;
* the car stands still and the comma is on the driver's home Wi-Fi.
"""

from __future__ import annotations

from collections.abc import Callable
import subprocess
import time

HOME_WIFI = "home"
STILL = 0.3  # m/s
STILL_SECONDS = 5.0  # this long, so that a stop at a light with the brake pulled does not count at once
CHECK_WIFI = 15.0  # s


def wifi_name() -> str:
  """The Wi-Fi network the comma is on, or ""."""
  try:
    listed = subprocess.run(["nmcli", "-t", "-f", "ACTIVE,SSID", "device", "wifi", "list", "--rescan", "no"], capture_output=True, text=True,
                            timeout=5, check=True).stdout
  except (OSError, subprocess.SubprocessError):
    return ""
  return next((line.partition(":")[2].replace("\\:", ":") for line in listed.splitlines() if line.startswith("yes:")), "")


class Parked:
  def __init__(self, *, sm=None, wifi: Callable[[], str] = wifi_name, clock: Callable[[], float] = time.monotonic):
    if sm is None:
      from openpilot.cereal import messaging
      sm = messaging.SubMaster(["deviceState", "carState"])
    self._sm, self._wifi, self._clock = sm, wifi, clock
    self._still_since: float | None = None
    self._name, self._asked = "", -1e9
    self.why = ""

  def __call__(self) -> bool:
    self.why = self._reason()
    return bool(self.why)

  def _reason(self) -> str:
    sm, now = self._sm, self._clock()
    sm.update(0)
    if sm.seen["deviceState"] and sm.alive["deviceState"] and not sm["deviceState"].started:
      self._still_since = None
      return "The car is off"
    if not sm.seen["carState"] or not sm.alive["carState"]:
      self._still_since = None
      return ""
    car = sm["carState"]
    if abs(car.vEgo) > STILL:
      self._still_since = None
      return ""
    self._still_since = now if self._still_since is None else self._still_since
    if now - self._still_since < STILL_SECONDS:
      return ""
    if car.parkingBrake:
      return "The parking brake is on"
    if now - self._asked > CHECK_WIFI:
      self._asked, self._name = now, self._wifi()
    return "Standing still at home" if self._name == HOME_WIFI else ""
