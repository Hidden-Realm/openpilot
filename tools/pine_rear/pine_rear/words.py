"""What the window says about each part, in plain words: whether it is good, and what to do when it is not."""

from __future__ import annotations

from pine_rear.engine import Status
from pine_rear.link import State

GOOD, WAITING, BAD = "good", "waiting", "bad"
SWITCH = 'On the comma, turn on "PINE: Rear Camera On A Computer", and set Jetlink to "USB computer" for the cable.'
CODE = "Over Wi-Fi the comma wants its code. It is shown at the same switch on the comma. Enter it in Settings."


def comma(link: State) -> tuple[str, str, str]:
  """How it is, a short word and a sentence."""
  over = {"cable": "USB cable", "Wi-Fi": "Wi-Fi"}.get(link.over, link.over)
  return {
    "apart": (WAITING, "Not connected", "A recording is played. The comma gets nothing of it."),
    "connected": (GOOD, f"Connected over {over}", "The comma gets what this camera sees."),
    "looking": (WAITING, "Looking for the comma", SWITCH),
    "code": (BAD, "Wrong code" if link.why == "wrong" else "Code needed", CODE),
    "busy": (BAD, "The cable is in use", "Another program has the rear camera's part of the cable. Is this one open twice?"),
    "version": (BAD, "Versions differ", "The comma and this program do not fit together. Update both."),
    "lost": (WAITING, "Connecting again", link.why[:1].upper() + link.why[1:] if link.why else ""),
  }.get(link.what, (WAITING, link.what, link.why))


def camera(status: Status, rate: float) -> tuple[str, str, str]:
  return {
    "running": (GOOD, f"{rate:.0f} pictures a second" if rate else "Starting", status.camera_name),
    "small": (BAD, "Small pictures", f"{status.camera_name} gives less than 720 lines. Choose another camera, or another USB port."),
    "opening": (WAITING, "Opening", status.camera_name),
    "looking": (WAITING, "No camera", "Plug the camera into this computer."),
    "gone": (BAD, "No pictures", "Is another program using the camera? In Windows' privacy settings, desktop apps must be allowed to use it."),
    "ended": (WAITING, "The recording is over", status.camera_name),
  }.get(status.camera, (WAITING, status.camera, status.camera_name))


def detector(status: Status) -> tuple[str, str, str]:
  if status.detector == "starting":
    return WAITING, "Starting", "It tries out how much the graphics card has time for."
  if status.detector == "off":
    return BAD, "Off", "No cars are found."
  if status.resting:
    return WAITING, "Slowed down", "Jetlink's driving model needs the graphics card."
  return GOOD, f"{status.took * 1000:.0f} ms a look", status.detector


def aim(status: Status, aimed: bool, moving: bool, known: bool, connected: bool) -> tuple[str, str, str]:
  if aimed:
    return GOOD, "Found", "It is kept up to date while you drive."
  if not connected:
    return WAITING, "Not known yet", "It is found while driving, once the comma is connected."
  if not (moving and known):
    return WAITING, "Not known yet", "Drive straight for a minute or two, faster than 15 mph. Until then distances are rough."
  return WAITING, f"{status.aimed * 100:.0f} % found", "Keep driving straight."
