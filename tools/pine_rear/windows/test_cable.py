"""One USB cable for Jetlink and for the rear camera's program, on a real Windows with an emulated comma (emulated_cable.py).

The comma's own program and this folder's program talk over it while Jetlink's released server uses its half of it. Needs Windows,
usbip-win2, administrator rights, Jetlink's repository and its server:

    python test_cable.py path/to/jetlink path/to/jetlink-server.exe [scenario ...]

With PROGRAM and FILM in the environment the built program is tried as well: it plays the film as its camera.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
import types

HERE = Path(__file__).resolve().parent
JETLINK, SERVER = Path(sys.argv[1]).resolve(), sys.argv[2]
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[2]), str(JETLINK / "windows"), str(JETLINK)]

import emulated_comma
from emulated_cable import Cable, Device

cable = Cable()
emulated_comma.EmulatedComma = lambda: cable  # Jetlink's own test drives this one instead of its own
import test_usb

from openpilot.starpilot.pine.rear import lines, receiver
from pine_rear import usb_link
from pine_rear.link import Link

device = Device(cable)
lines.os = types.SimpleNamespace(**{**vars(lines.os), "read": device.read, "write": device.write})
CAR = [-12.0, 3.5, 0.0, 31.0, 0.0]


class Car:
  """As the film has it: 26 m/s in the middle of a lane."""

  def read(self) -> dict:
    return {"v": 26.0, "w": 0.0, "on": True, "lanes": [[5.4, 0.95], [1.8, 0.95], [-1.8, 0.95], [-5.4, 0.95]], "edges": [[5.8, 0.3], [-9.4, 0.3]]}


class Comma:
  """The comma's program, as it runs there."""

  def __init__(self):
    import threading
    self.folder = Path(tempfile.mkdtemp())
    self.log: list[str] = []
    self.receiver = receiver.Receiver(port=0, bind="127.0.0.1", code=lambda: "", car=Car, cable=lines.CableLine("", lambda path: Device.NUMBER),
                                      seen=str(self.folder / "seen"), status=str(self.folder / "status"), beside=str(self.folder / "beside"),
                                      log=self.log.append)
    threading.Thread(target=self._run, daemon=True).start()

  def _run(self) -> None:
    while True:
      self.receiver.step()


class Program:
  """This folder's program, without a camera: a car comes up on the left."""

  def __init__(self):
    self.heard: list[tuple[float, dict]] = []
    self.link = Link(lambda message, now: self.heard.append((now, message)), wifi=False)

  def say(self, seconds: float) -> None:
    until = time.monotonic() + seconds
    while time.monotonic() < until:
      x, y, yaw, vx, vy = CAR
      self.link.tell({"cars": [[1, "car", x, y, yaw, vx, vy, True, 1.0]] * 20, "lines": [], "sees": [-2.7, 0.0, 0.9], "taken": time.monotonic()})
      time.sleep(1 / 30)

  def wait(self, seconds: float) -> float:
    began = time.monotonic()
    while self.link.state.what != "connected":
      if time.monotonic() - began > seconds:
        raise AssertionError(f"the program did not find the comma: {self.link.state}; Windows shows {usb_link.find()}")
      time.sleep(0.05)
    return time.monotonic() - began


def sees() -> str:
  service = "(Get-PnpDeviceProperty -InstanceId $_.InstanceId -KeyName DEVPKEY_Device_Service).Data"
  command = f"Get-PnpDevice -PresentOnly | Where-Object InstanceId -match 'VID_1209' | ForEach-Object {{ $_.Status + ' ' + $_.InstanceId + ' ' + {service} }}"
  done = subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True, timeout=60)
  return (done.stdout + done.stderr).strip()


def as_before(program: str) -> str:
  """With the rear camera off the comma is what it always was, and Windows has known it that way when it is switched on."""
  server = test_usb.Server(program)
  cable.rear, cable.serial = False, "emulated"
  try:
    test_usb.plug()
    took = test_usb.hello()[1]
    assert usb_link.find() is None, "there is no rear camera's interface to be found"
    return f"Jetlink alone answered in {took:.2f} s\n{sees()}"
  finally:
    server.stop()
    cable.rear, cable.serial = True, "emulated-rear"


def alone(_program: str) -> str:
  """The rear camera's program without Jetlink on the computer."""
  app = Program()
  try:
    test_usb.plug()
    took = app.wait(60)
    app.say(3)
    assert comma.receiver.reports > 60, f"{comma.receiver.reports} reports came"
    assert len(app.heard) > 40, f"heard {len(app.heard)} times"
    assert app.heard[-1][1]["hold"] == [True, False], app.heard[-1][1]
    return f"found after {took:.1f} s, {comma.receiver.reports} reports of {app.link.sent}, {len(app.heard)} words from the comma\n{sees()}"
  finally:
    app.link.close()


def both(program: str) -> str:
  """Jetlink's server and the program at the same time."""
  server, app = test_usb.Server(program), Program()
  try:
    test_usb.plug()
    app.wait(60)
    took, before = [], comma.receiver.reports
    for _ in range(5):
      client, seconds = test_usb.hello()
      took.append(seconds)
      app.say(1)
      client.leave("provisioned")
    gaps = [later[0] - one[0] for one, later in zip(app.heard[5:], app.heard[6:], strict=False)]
    reports = comma.receiver.reports - before
    assert reports > 100 and max(gaps) < 1.0, f"{reports} reports, the longest silence {max(gaps):.2f} s"
    usual, longest = statistics.median(gaps) * 1000, max(gaps) * 1000
    return f"hellos in {', '.join(f'{seconds:.2f}' for seconds in took)} s; {reports} reports, words from the comma every {usual:.0f} ms, at most {longest:.0f}"
  finally:
    app.link.close()
    server.stop()


def again(program: str) -> str:
  """Out and in again, as with every start of the car; and the program is closed and opened."""
  server, app, took = test_usb.Server(program), Program(), []
  try:
    for _ in range(4):
      test_usb.plug()
      found = app.wait(60)
      took.append((test_usb.hello()[1], found))
      app.say(0.5)
      test_usb.unplug()
      until = time.monotonic() + 10
      while app.link.state.what == "connected" and time.monotonic() < until:
        time.sleep(0.05)
      assert app.link.state.what != "connected", "it did not notice that the cable is out"
    app.link.close()
    test_usb.plug()
    for _ in range(4):
      app = Program()
      app.wait(20)
      app.say(0.5)
      assert app.heard, "the comma did not speak"
      app.link.close()
      time.sleep(1.5)
    return "Jetlink and the program after " + ", ".join(f"{one:.2f} and {other:.1f}" for one, other in took) + " s; opened four times"
  finally:
    app.link.close()
    server.stop()


def screenshot(target: Path) -> None:
  steps = ("Add-Type -AssemblyName System.Windows.Forms, System.Drawing", "$b = [System.Windows.Forms.SystemInformation]::VirtualScreen",
           "$p = New-Object System.Drawing.Bitmap $b.Width, $b.Height", "$g = [System.Drawing.Graphics]::FromImage($p)",
           "$g.CopyFromScreen($b.Left, $b.Top, 0, 0, $p.Size)", f"$p.Save('{target.resolve()}')")
  subprocess.Popen(["powershell", "-NoProfile", "-Command", "; ".join(steps)])


def built(server_program: str) -> str:
  """The program as people get it, with its real detector, next to Jetlink."""
  home = Path(tempfile.mkdtemp())
  server = test_usb.Server(server_program)
  running, seen = None, []
  try:
    test_usb.plug()
    test_usb.hello()
    before = comma.receiver.reports
    running = subprocess.Popen([os.environ["PROGRAM"], os.environ["FILM"], "--connect", "--seconds", "45"], env={**os.environ, "APPDATA": str(home)})
    began, pictured = time.monotonic(), False
    until, last = began + 75, None
    while running.poll() is None and time.monotonic() < until:
      try:
        report = json.loads((comma.folder / "seen").read_text())
      except (OSError, ValueError):
        report = None
      if report is not None and report != last and report["told"] > began:
        last = report
        seen.append((time.monotonic(), len(report["cars"]), sum(line[2] is not None for line in report["lines"])))
      if not pictured and seen and time.monotonic() - seen[0][0] > 5 and os.environ.get("SCREENSHOT"):
        pictured = True
        screenshot(Path(os.environ["SCREENSHOT"]))
      time.sleep(0.01)
    reports = comma.receiver.reports - before
    log = (home / "PINE Rear Camera" / "log.txt").read_text(encoding="utf-8")
    print(log, flush=True)
    assert running.poll() == 0, f"it ended with {running.poll()}"
    cars, painted = max((one[1] for one in seen), default=0), max((one[2] for one in seen), default=0)
    assert reports > 100 and cars >= 2 and painted >= 2, f"{reports} reports, at most {cars} cars and {painted} painted lines at once"
    return f"{reports} reports, at most {cars} cars and {painted} painted lines at once"
  finally:
    if running is not None and running.poll() is None:
      running.kill()
    server.stop()


def main() -> int:
  global comma
  failed, results, names = 0, [], sys.argv[3:]
  comma = Comma()
  test_usb.unplug()
  for scenario in (as_before, alone, both, again, *((built,) if os.environ.get("PROGRAM") else ())):
    if names and scenario.__name__ not in names:
      continue
    print(f"== {scenario.__name__}", flush=True)
    try:
      results.append(f"ok    {scenario.__name__}: {scenario(SERVER)}")
    except Exception as error:
      traceback.print_exc()
      print(sees(), flush=True)
      failed += 1
      results.append(f"FAIL  {scenario.__name__}: {type(error).__name__}: {error}")
    finally:
      test_usb.unplug()
    time.sleep(2)
  print("\n".join(["", *results, *comma.log[-12:]]), flush=True)
  return failed


if __name__ == "__main__":
  sys.exit(main())
