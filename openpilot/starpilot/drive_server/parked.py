"""Whether the car is parked. A manual car has no park gear, so gears are never asked.

Any one of these is enough:
* the comma is offroad: the ignition is off;
* the car stands still with its parking brake on;
* the car stands still and the comma is on the driver's home Wi-Fi, which it learns by itself (home_wifi.py).
"""

from __future__ import annotations

from collections.abc import Callable
import subprocess
import time

from openpilot.starpilot.drive_server.home_wifi import HomeWifi

STILL = 0.3  # m/s
STANDING_SECONDS = 20.0  # of standing still anywhere, after which downloads are allowed: no light is missed for them
STILL_SECONDS = 5.0  # this long, so that a stop at a light with the brake pulled does not count at once
CHECK_WIFI = 15.0  # s
MOVING = 10.0  # m/s: a network that is still there now came along
CHECK_ALONG = 60.0  # s


def wifi_name() -> str:
  """The Wi-Fi network the comma is on, or ""."""
  try:
    listed = subprocess.run(["nmcli", "-t", "-f", "ACTIVE,SSID", "device", "wifi", "list", "--rescan", "no"], capture_output=True, text=True,
                            timeout=5, check=True).stdout
  except (OSError, subprocess.SubprocessError):
    return ""
  return next((line.partition(":")[2].replace("\\:", ":") for line in listed.splitlines() if line.startswith("yes:")), "")


class Parked:
  def __init__(self, *, sm=None, wifi: Callable[[], str] = wifi_name, clock: Callable[[], float] = time.monotonic,
               home: HomeWifi | None = None):
    if sm is None:
      from openpilot.cereal import messaging
      sm = messaging.SubMaster(["deviceState", "carState"])
    self._sm, self._wifi, self._clock, self._home = sm, wifi, clock, home or HomeWifi()
    self._still_since: float | None = None
    self._name, self._asked = "", -1e9
    self._off = False
    self.why = ""
    self.standing = False  # parked, or standing still for a while: enough to read recordings, not to make videos

  def __call__(self) -> bool:
    self.why = self._reason()
    self.standing = bool(self.why) or self._still_since is not None and self._clock() - self._still_since >= STANDING_SECONDS
    return bool(self.why)

  def _reason(self) -> str:
    sm, now = self._sm, self._clock()
    sm.update(0)
    if sm.seen["deviceState"] and sm.alive["deviceState"] and not sm["deviceState"].started:
      self._still_since = None
      if now - self._asked > CHECK_WIFI:
        passed = min(now - self._asked, 2 * CHECK_WIFI) if self._off else 0.0
        self._asked, self._off, self._name = now, True, self._wifi()
        self._home.parked_on(self._name, passed)
      return "The car is off"
    self._off = False
    if not sm.seen["carState"] or not sm.alive["carState"]:
      self._still_since = None
      return ""
    car = sm["carState"]
    if abs(car.vEgo) > STILL:
      self._still_since = None
      if abs(car.vEgo) > MOVING and now - self._asked > CHECK_ALONG:
        self._asked, self._name = now, self._wifi()
        self._home.came_along(self._name)
      return ""
    self._still_since = now if self._still_since is None else self._still_since
    if now - self._still_since < STILL_SECONDS:
      return ""
    if car.parkingBrake:
      return "The parking brake is on"
    if now - self._asked > CHECK_WIFI:
      self._asked, self._name = now, self._wifi()
    return "Standing still at home" if self._home.is_home(self._name) else ""
