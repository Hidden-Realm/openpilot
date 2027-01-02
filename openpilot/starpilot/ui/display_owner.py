"""Parked, source-bound editor for the opt-in native display preferences."""

from collections.abc import Callable
from dataclasses import replace
import math

from openpilot.starpilot.ui.display_preferences import (
  AUTO, GPU_LOADING, BRIGHTNESS, CUSTOM_KEYS, DISPLAY_SWITCHES, KEYS, MASTER, MAX_SCREEN_OFF_MINUTES, RETAIN_CAMERA_SATURATION,
  SCREEN_OFF, SCREEN_OFF_DESCRIPTION, SCREEN_OFF_MINUTES, default_value, read_choice,
)
from openpilot.starpilot.ui.feature_settings_state import FeatureRow, FeatureSettingsRequest, FeatureSettingsState
from openpilot.starpilot.ui.presentation import Profile
from openpilot.starpilot.pine import settings as pine
from openpilot.starpilot.pine.rear import choices as rear
from openpilot.starpilot.pine.rear.protocol import spoken


LABELS = {
  MASTER: "Custom Display Settings",
  "ScreenBrightness": "Parked Brightness",
  "ScreenBrightnessOnroad": "Driving Brightness",
  "ScreenTimeout": "Parked Screen Timeout",
  "ScreenTimeoutOnroad": "Driving Interaction Timeout",
  SCREEN_OFF: "Turn Off Comma Screen",
  SCREEN_OFF_MINUTES: "On-Road Screen Off Timer",
  GPU_LOADING: "Keep Screen On While eGPU Loads",
  RETAIN_CAMERA_SATURATION: "Retain color saturation through all engagement levels",
  pine.KEY: "PINE 3D Road View",
  pine.KEY + "_cameras": "PINE: Find Traffic & Lane Markings",
  pine.KEY + "_map": "PINE: Mapped Roads",
  pine.KEY + "_larger": "PINE: Larger Detector With Jetlink",
  pine.KEY + "_rear": "PINE: Rear Camera On A Computer",
  pine.KEY + "_drives": "PINE: Drive Downloads On Wi-Fi",
}
PINE_REASONS = {
  pine.KEY: "Adds a button to the car screen that swaps the camera for PINE's 3D road. Off removes the button and loads none of it.",
  pine.KEY + "_cameras": "Reads the comma's cameras while PINE is open. It rests by itself when driving needs the comma.",
  pine.KEY + "_map": "Adds roads from Mapbox when they agree with the cameras. Needs a Mapbox key in Galaxy's navigation settings.",
  pine.KEY + "_larger": "Sees farther while a Jetlink or Chestnut runs the driving model. Uses the comma's own GPU.",
  pine.KEY + "_rear": "Shows cars behind, seen by a camera on a Windows computer with PINE's program. Changes what Jetlink's cable is to the computer.",
  pine.KEY + "_drives": "Anyone on the same Wi-Fi can open galaxy.local:8090 and download drives. Off leaves the comma's hotspot and Jetlink's cable.",
}
AUTO_PREFIX = "display:auto:"
INDEPENDENT = (SCREEN_OFF, SCREEN_OFF_MINUTES, GPU_LOADING, RETAIN_CAMERA_SATURATION)
BRIGHTNESS_CHOICES = ("Auto",) + tuple(f"{number}%" for number in range(5, 101))
TIMEOUT_CHOICES = tuple(f"{number} s" for number in range(5, 61, 5))


def pine_rear_reason(path=None) -> str:
  """While it is on: what a computer on Wi-Fi has to know."""
  code = rear.code(path)
  return "Needs no code on Jetlink's cable." + (f" A computer on Wi-Fi asks for this one: {spoken(code)}" if code else "")


def _display(key: str, value: int | None, valid: bool, unsupported: bool) -> str:
  if unsupported:
    return "Saved Off (unsupported)"
  if not valid or value is None:
    return "Invalid saved choice"
  if key in DISPLAY_SWITCHES:
    return "On" if value else "Off"
  if key in BRIGHTNESS:
    return "Auto" if value == AUTO else str(value)
  return str(value)


class DisplayOwner:
  def __init__(self, params, parked: Callable[[], bool], *, gpu_capable=None, pine_path=None):
    from openpilot.common.hardware import HARDWARE
    self.gpu_capable = HARDWARE.get_device_type() in ("tici", "mici") if gpu_capable is None else bool(gpu_capable)
    self.params = params
    self.parked = parked
    self.pine_path = pine_path

  def snapshot(self, profile: Profile) -> FeatureSettingsState:
    large = profile == Profile.LARGE
    parked = self.parked()
    saved = {key: read_choice(self.params, key, large=large) for key in KEYS}
    master = saved[MASTER]
    rows = []
    for key in KEYS:
      if key == GPU_LOADING and not self.gpu_capable:
        continue
      choice = saved[key]
      valid = choice.valid
      value = _display(key, choice.value, valid, choice.unsupported)
      if not choice.readable:
        reason = "Saved choice cannot be read"
      elif choice.unsupported:
        reason = "Choose Auto before enabling custom display"
      elif not valid:
        reason = "Choose default to repair"
      elif key in (SCREEN_OFF, GPU_LOADING):
        reason = (SCREEN_OFF_DESCRIPTION if key == SCREEN_OFF else
                  "Keep the driving screen awake while an eGPU model loads. Manual Screen Off still takes priority.")
      elif key == SCREEN_OFF_MINUTES:
        reason = "Requires Turn Off Comma Screen. 0 min uses the existing Driving Interaction Timeout."
      elif key == RETAIN_CAMERA_SATURATION:
        reason = "Keeps the road camera at full color even when disengaged."
      elif key != MASTER and master.value != 1:
        reason = "Saved; custom display is off"
      elif key == "ScreenTimeoutOnroad":
        reason = "Returns to driving view; also turns off the screen if no separate screen-off timer is set"
      else:
        reason = ""
      boolean = key in DISPLAY_SWITCHES
      repair = "Off" if boolean else "0 min" if key == SCREEN_OFF_MINUTES else "Auto" if key in BRIGHTNESS else "30 s" if key == "ScreenTimeout" else \
        "10 s" if large else "5 s"
      dependencies = (() if key in INDEPENDENT else tuple((name, saved[name].raw) for name in CUSTOM_KEYS) if key == MASTER else
                      ((MASTER, master.raw),))
      editable = parked and choice.readable and (boolean or key == SCREEN_OFF_MINUTES or master.valid and master.value == 1 or not valid)
      numeric = valid and not boolean and choice.value != AUTO
      rows.append(FeatureRow(key, LABELS[key], value, source=choice.raw,
                             choices=("Off", "On") if boolean else
                                     (("Auto",) if numeric else BRIGHTNESS_CHOICES) if key in BRIGHTNESS else (),
                             step=(1.0 if key in (*BRIGHTNESS, SCREEN_OFF_MINUTES) else 5.0) if valid and not boolean else 0.0,
                             minimum=0.0 if key == SCREEN_OFF_MINUTES else 5.0,
                             maximum=MAX_SCREEN_OFF_MINUTES if key == SCREEN_OFF_MINUTES else 100.0 if key in BRIGHTNESS else 60.0,
                             unit=("%" if key in BRIGHTNESS else "min" if key == SCREEN_OFF_MINUTES else "s") if valid and not boolean else "",
                             available=editable, reason=reason,
                             repair_value=repair if not valid and choice.readable else "",
                             dependencies=dependencies))
      if key in BRIGHTNESS and valid and choice.value != AUTO:
        rows.append(FeatureRow(AUTO_PREFIX + key, "Use Auto " + LABELS[key], "Fixed level saved",
                               source=choice.raw, available=editable,
                               repair_value="Auto", dependencies=((MASTER, master.raw),)))
    defaults = {key: ('Off' if key in DISPLAY_SWITCHES else 'Auto' if key in BRIGHTNESS else str(default_value(key, large=large)))
                for key in KEYS}
    rows = tuple(replace(row, default_value=defaults[row.key]) if row.key in defaults else row for row in rows)
    # Kept in its own small file, beside StarPort's other data: see pine/settings.py.
    choices = pine.read(self.pine_path)
    rows += tuple(FeatureRow(key, LABELS[key], "On" if choices[choice] else "Off", choices=("Off", "On"), available=parked, default_value="On",
                             reason=pine_rear_reason(self.pine_path) if choice == "rear" and choices[choice] else PINE_REASONS[key])
                  for key, choice in pine.SWITCHES.items())
    return FeatureSettingsState(page="display", title="Display", subtitle="Saved brightness and interaction timing.",
                                rows=tuple(rows), parked=parked)

  def apply(self, request: FeatureSettingsRequest) -> bool:
    if request.key in pine.SWITCHES:
      if request.value not in ("Off", "On") or not self.parked():
        return False
      if pine.SWITCHES[request.key] == rear.CHOICE and request.value == "Off":
        rear.forget_code(self.pine_path)
      return pine.write(self.pine_path, **{pine.SWITCHES[request.key]: request.value == "On"})
    key = request.key.removeprefix(AUTO_PREFIX)
    if key not in KEYS or not self.parked() or key == GPU_LOADING and not self.gpu_capable:
      return False
    if request.key.startswith(AUTO_PREFIX) and key not in BRIGHTNESS:
      return False
    if key in DISPLAY_SWITCHES:
      if request.value not in ("Off", "On"):
        return False
      desired = int(request.value == "On")
    elif key in BRIGHTNESS:
      if request.value == "Auto":
        desired = AUTO
      else:
        try:
          number = float(request.value.removesuffix("%"))
        except ValueError:
          return False
        if not math.isfinite(number) or not number.is_integer() or not 5 <= number <= 100:
          return False
        desired = int(number)
    elif key == SCREEN_OFF_MINUTES:
      try:
        number = float(request.value.removesuffix(" min"))
      except ValueError:
        return False
      if not number.is_integer() or not 0 <= number <= MAX_SCREEN_OFF_MINUTES:
        return False
      desired = int(number)
    else:
      try:
        number = float(request.value.removesuffix(" s"))
      except ValueError:
        return False
      if not math.isfinite(number) or not number.is_integer() or int(number) % 5 or not 5 <= number <= 60:
        return False
      desired = int(number)
    for final in (False, True):
      if not self.parked():
        return False
      observed = read_choice(self.params, key, large=True)
      if not observed.readable or observed.raw != request.expected:
        return False
      # Turning the master off stays available even when other saved choices
      # are corrupt or have changed while the user was viewing the page.
      if key not in INDEPENDENT and not (key == MASTER and desired == 0):
        expected = dict(request.dependencies)
        required = set(CUSTOM_KEYS) if key == MASTER else {MASTER}
        if set(expected) != required:
          return False
        for name in required:
          source = read_choice(self.params, name, large=True)
          if not source.readable or source.raw != expected[name] or (key == MASTER and not source.valid):
            return False
          if key != MASTER and observed.valid and (not source.valid or source.value != 1):
            return False
      if not final:
        continue
    try:
      if key in DISPLAY_SWITCHES:
        self.params.put_bool(key, bool(desired), block=True)
      else:
        self.params.put(key, desired, block=True)
    except (OSError, KeyError, TypeError, ValueError):
      return False
    result = read_choice(self.params, key, large=True)
    return result.readable and result.valid and result.value == desired
