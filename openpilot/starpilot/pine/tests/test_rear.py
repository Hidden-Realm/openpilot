"""The rear camera's computer: what it may say, who may call, what its cars mean for a lane change, and how they get into the 3D view."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

from openpilot.starpilot.pine import beside, settings
from openpilot.starpilot.pine.rear import choices, lines, protocol, receiver, status
from openpilot.starpilot.pine.rear.road_behind import MODEL_X, RoadBehind
from openpilot.starpilot.pine.rear.traffic import Traffic
from openpilot.starpilot.pine.sense.tracks import Tracker

ROOT = Path(__file__).resolve().parents[4]
CODE = "ABCDEFGH"
SEES = [-2.7, 0.0, 0.9]


def car(x, y, vx, number=1, kind="car", yaw=0.0, vy=0.0):
  return [number, kind, x, y, yaw, vx, vy, True, 1.0]


# What is said

def test_messages_out_of_a_stream():
  reader = protocol.Reader()
  data = protocol.pack({"a": 1}) + protocol.pack({"b": [1, 2]})
  assert [message for at in range(len(data)) for message in reader.feed(data[at:at + 1])] == [{"a": 1}, {"b": [1, 2]}]
  for bad in (b"[1]\n", b"{\n", b"\xff\n", b"1\n", b"[" * 5000 + b"\n", b"x" * (protocol.LONGEST + 2)):
    with pytest.raises(ValueError):
      protocol.Reader().feed(bad)
    assert protocol.Reader(strict=False).feed(bad + b"\n" + protocol.pack({"c": 1}))[-1:] == [{"c": 1}]


def test_no_message_fills_the_last_packet_of_the_cable():
  for length in range(470, 530):
    data = protocol.packet({"a": "x" * length})
    assert len(data) % 512 and protocol.Reader().feed(data) == [{"a": "x" * length}]


def test_only_what_can_be_is_let_in():
  good = car(-12.0, 3.5, 30.0)
  nonsense = [None, 7, [], good[:-1], [1, "ufo", *good[2:]], [*good[:2], 1e9, *good[3:]], [*good[:2], float("nan"), *good[3:]], [*good[:2], "1", *good[3:]],
              [True, *good[1:]], [-1, *good[1:]]]
  paint = [[1, 0.0, 3, 12.2, 1.0], [4, 0.0, 3, 12.2, 1.0], [0, 0.0, None, 12.2, 1.0], "x"]
  seen = protocol.clean({"cars": [*nonsense, good], "lines": paint, "sees": SEES, "old": 0.05})
  assert seen == {"old": 0.05, "cars": [good], "lines": [[1, 0.0, 3, 12.2, 1.0], [0, 0.0, None, 12.2, 1.0]], "sees": SEES}
  assert len(protocol.clean({"cars": [good] * 500})["cars"]) == protocol.MOST_CARS
  assert protocol.clean({"cars": 3, "lines": {}, "sees": [1]}) == {"old": 0.0, "cars": [], "lines": [], "sees": None}
  with pytest.raises(ValueError):
    protocol.clean({"old": -4})


def test_the_code_is_proven_and_never_told():
  code = protocol.new_code()
  assert len(code) == 8 and protocol.plain(protocol.spoken(code).lower()) == code
  said = protocol.proof(protocol.spoken(code), "nonce")
  assert code not in said and protocol.proven(code, "nonce", said)
  assert not protocol.proven(code, "other", said) and not protocol.proven(code, "nonce", None) and not protocol.proven("", "nonce", protocol.proof("", "nonce"))


# Switching it on

def test_it_is_off_until_it_is_wanted(tmp_path):
  path = tmp_path / "pine"
  assert settings.DEFAULT["rear"] is False
  wanted = choices.cable_wanted(path, clock=iter(range(0, 1000, 10)).__next__)
  assert not wanted()
  settings.write(path, rear=True)
  assert wanted()
  code = choices.code(path)
  assert protocol.plain(code) == code and choices.code(path) == code and oct(os.stat(tmp_path / choices.CODE).st_mode)[-3:] == "600"
  choices.forget_code(path)
  choices.forget_code(path)
  assert choices.code(path) != code


def test_windows_finds_it_by_one_guid_everywhere():
  script = (ROOT / "jetlink_repo/jetlink/comma/jetlink-root.sh").read_text()
  assert re.search(r"^REAR_GUID='(.*)'", script, re.M).group(1) == protocol.GUID
  assert re.search(r"^REAR_DEVICE=(\S+)", script, re.M).group(1) == protocol.DEVICE


def test_the_gadget_gets_the_interface_first_and_loses_it_again(tmp_path):
  """The script's own functions, on folders in place of the kernel's."""
  script = (ROOT / "jetlink_repo/jetlink/comma/jetlink-root.sh").read_text()
  functions = script[script.index("rear_linked() {"):script.index("# -- subcommands")]
  names = "\n".join(line for line in script.splitlines() if re.match(r"(REAR_FN|REAR_GUID|FFS_NAME)=", line))
  gadget, knobs = tmp_path / "gadget", tmp_path / "knobs"
  for folder in ("functions/mtp.rear/os_desc/interface.MTP", "functions/ffs.jetlink", "configs/c.1"):
    (gadget / folder).mkdir(parents=True)
  (gadget / "configs/c.1/ffs.jetlink").symlink_to(gadget / "functions/ffs.jetlink")
  knobs.mkdir()
  device = tmp_path / "mtp_usb"
  device.touch()

  def run(what: str) -> None:
    places = f"GADGET={gadget}; MTP_PARAMS={knobs}; REAR_DEVICE={device}; OPENPILOT_USER=$(id -un)"
    whole = "\n".join(("fail() { echo $1 >&2; exit 1; }", names, places, functions, f"cd {gadget}", what))
    subprocess.run(["bash", "-euc", whole], check=True)
  run("rear_add")
  named = gadget / "functions/mtp.rear/os_desc/interface.MTP"
  assert (named / "compatible_id").read_text() == "WINUSB\n" and (named / "DeviceInterfaceGUID/data").read_text() == protocol.GUID
  assert (named / "DeviceInterfaceGUID/type").read_text() == "1\n" and (knobs / "mtp_rx_req_len").read_text() == "16384\n"
  # Jetlink's own link was taken away, so that it comes after this one when it is made again
  assert sorted(one.name for one in (gadget / "configs/c.1").iterdir()) == ["mtp.rear"]
  assert oct(device.stat().st_mode)[-3:] == "600"
  (gadget / "configs/c.1/ffs.jetlink").symlink_to(gadget / "functions/ffs.jetlink")
  run("rear_add")
  assert (gadget / "configs/c.1/ffs.jetlink").is_symlink()  # a second time nothing is unlinked: that would pull the cable
  run("rear_remove")
  assert not (gadget / "configs/c.1/mtp.rear").is_symlink() and (gadget / "functions/mtp.rear").is_dir()  # it must stay: /dev/mtp_usb may be open


# Who may call

class Car:
  def read(self) -> dict:
    return {"v": 30.0, "w": 0.0, "on": True}


@pytest.fixture
def listening(tmp_path):
  made = []

  def start(**more):
    one = receiver.Receiver(port=0, bind="127.0.0.1", code=lambda: CODE, car=Car, seen=str(tmp_path / "seen"), status=str(tmp_path / "status"),
                            beside=str(tmp_path / "beside"), log=lambda text: None, **more)
    over = threading.Event()

    def work():
      while not over.is_set():
        one.step()
    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    made.append((one, over, thread))
    return one
  yield start
  for one, over, thread in made:
    over.set()
    thread.join(3.0)
    one.close()


class Phone:
  """A computer that calls over Wi-Fi."""

  def __init__(self, port: int):
    self.sock = socket.create_connection(("127.0.0.1", port), timeout=5)
    self.reader, self.heard = protocol.Reader(), []

  def say(self, message: dict) -> None:
    self.sock.sendall(protocol.pack(message))

  def hear(self, which: str) -> dict:
    while True:
      for message in self.heard:
        if which in message:
          self.heard.remove(message)
          return message
      data = self.sock.recv(65536)
      if not data:
        raise EOFError
      self.heard += self.reader.feed(data)

  def greet(self, code: str = CODE) -> None:
    self.say({"hello": protocol.VERSION, "app": "test"})
    self.say({"proof": protocol.proof(code, self.hear("nonce")["nonce"])})


def until(true, seconds: float = 5.0) -> bool:
  end = time.monotonic() + seconds
  while not (value := true()) and time.monotonic() < end:
    time.sleep(0.01)
  return bool(value)


def test_a_computer_calls_and_both_tell_what_they_know(listening, tmp_path):
  comma = listening()
  seen, told = str(tmp_path / "seen"), str(tmp_path / "beside")
  phone = Phone(comma.port)
  phone.greet()
  assert phone.hear("yes")["yes"] is True
  for _ in range(20):
    phone.say({"seen": {"cars": [car(-9.0, 3.5, 31.0), car(-30.0, 0.0, 30.0, 2)], "lines": [], "sees": SEES, "old": 0.03}})
    time.sleep(0.03)
  report = receiver.behind(time.monotonic(), path=seen)
  assert [one[0] for one in report["cars"]] == [1, 2] and report["told"] - report["at"] == pytest.approx(0.03, abs=0.002)
  assert receiver.behind(time.monotonic(), report["told"], seen) is None  # nothing newer
  assert receiver.behind(time.monotonic() + 5, path=seen) is None  # old
  assert until(lambda: beside._read(told) == (True, False))
  assert phone.hear("v")["v"] == 30.0
  assert until(lambda: json.loads((tmp_path / "status").read_text())["sees"])
  state = status.StatusFeed(str(tmp_path / "status"))
  assert state.read(time.monotonic()) == ("on, over Wi-Fi", False)
  phone.sock.close()
  assert until(lambda: comma.computer is None)


@pytest.mark.parametrize("first", [b'{"seen": {"cars": []}}\n', b"GET / HTTP/1.1\r\n\r\n", b"\x00" * 100 + b"\n", b'{"hello": 99}\n'])
def test_who_does_not_say_hello_is_sent_away(listening, tmp_path, first):
  comma = listening()
  phone = Phone(comma.port)
  phone.sock.sendall(first)
  with pytest.raises((EOFError, ConnectionError)):
    while True:
      phone.hear("yes")
  assert comma.computer is None and not (tmp_path / "seen").exists()


def test_a_wrong_code_gets_nowhere_and_makes_the_next_one_wait(listening, tmp_path):
  comma = listening()
  phone = Phone(comma.port)
  phone.greet("WRNGWRNG")
  assert phone.hear("no") == {"no": "code"}
  again = Phone(comma.port)
  with pytest.raises((EOFError, ConnectionError)):
    again.greet()
  assert comma.computer is None and not (tmp_path / "seen").exists()


def test_everybody_on_the_wifi_may_ask_where_the_comma_is(listening):
  comma = listening()
  with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as asking:
    asking.settimeout(3)
    asking.sendto(b"something else", ("127.0.0.1", comma.port))
    asking.sendto(protocol.ASK, ("127.0.0.1", comma.port))
    assert asking.recvfrom(100)[0] == protocol.ANSWER


class Cable:
  """Both directions of the cable, as the kernel's device has them."""
  NUMBER = 1 << 20

  def __init__(self, monkeypatch):
    self.to_comma, self.to_computer = os.pipe(), os.pipe()
    monkeypatch.setattr(lines, "os", SimpleNamespace(read=lambda _, size: os.read(self.to_comma[0], size),
                                                     write=lambda _, data: os.write(self.to_computer[1], data)))

  def say(self, message: dict) -> None:
    os.write(self.to_comma[1], protocol.packet(message))


def test_the_cable_needs_no_code_and_outlives_programs(listening, monkeypatch, tmp_path):
  cable = Cable(monkeypatch)
  comma = listening(cable=lines.CableLine("", lambda path: Cable.NUMBER))
  reader = protocol.Reader(strict=False)
  for _ in range(2):
    os.write(cable.to_comma[1], b'{"seen": {"ca')  # the last program ended in the middle
    cable.say({})
    cable.say({"hello": protocol.VERSION, "app": "test"})
    heard: list[dict] = []
    while not any("v" in message for message in heard):
      heard += reader.feed(os.read(cable.to_computer[0], 65536))
    assert any(message.get("yes") for message in heard)
    before = comma.reports
    cable.say({"seen": {"cars": [car(-12.0, 0.0, 30.0)], "sees": SEES}})
    assert until(lambda before=before: comma.reports > before)
    assert comma.computer is not None and comma.computer.line.over == "cable"


# A lane change

def waits(cars, speed=30.0, turn=0.0, seconds=0.5, sees=SEES):
  traffic = Traffic()
  for _ in range(round(6 / 0.05)):
    traffic.move(speed, turn, 0.05)  # the way we came
  for step in range(round(seconds / 0.05)):
    moved = [[one[0], one[1], one[2] + (one[5] - speed) * step * 0.05, *one[3:]] for one in cars]
    traffic.report({"cars": moved, "sees": sees, "old": 0.0}, turn)
    traffic.move(speed, turn, 0.05)
    held = traffic.hold(0.05)
  return held


def test_who_is_in_the_way_of_a_lane_change():
  assert waits([car(-6.0, 3.5, 30.0)]) == (True, False)
  assert waits([car(-6.0, -3.5, 30.0)]) == (False, True)
  assert waits([car(-45.0, 3.5, 42.0)]) == (True, False)  # far, but 12 m/s faster
  assert waits([car(-45.0, 3.5, 31.0)]) == (False, False)
  assert waits([car(-6.0, 0.0, 30.0)]) == (False, False)  # right behind us
  assert waits([car(-6.0, 7.2, 30.0)]) == (False, False)  # two lanes over
  assert waits([car(-14.0, 3.5, 24.0)]) == (False, False)  # we have passed it
  assert waits([car(-8.0, 3.5, -25.0, yaw=math.pi)]) == (False, False)  # oncoming
  assert waits([car(-8.0, -3.5, 0.0)]) == (False, False)  # parked
  assert waits([car(-6.0, 3.5, 30.0)], seconds=0.1) == (False, False)  # one look is not enough


def test_a_car_far_behind_in_our_own_lane_on_a_curve_is_not_beside_us():
  bend, speed = 0.005, 30.0
  far = 50.0  # back along the curve: to the left of straight back, as far as the curve went
  x, y = -math.sin(bend * far) / bend, (1 - math.cos(bend * far)) / bend
  assert y > 5
  here = car(x, y, 42 * math.cos(bend * far), vy=-42 * math.sin(bend * far))
  assert waits([here], speed, bend * speed, seconds=0.25) == (False, False)
  left = [*here[:2], x + 3.6 * math.sin(bend * far), y + 3.6 * math.cos(bend * far), *here[4:]]
  assert waits([left], speed, bend * speed, seconds=0.25) == (True, False)


def test_who_came_up_beside_us_is_still_there_out_of_sight():
  traffic = Traffic()
  traffic.move(30.0, 0.0, 0.05)
  for _ in range(20):
    traffic.report({"cars": [car(-4.0, 3.5, 30.0)], "sees": SEES, "old": 0.0}, 0.0)
    traffic.move(30.0, 0.0, 0.05)
    traffic.hold(0.05)
  for _ in range(40):
    traffic.move(30.0, 0.0, 0.05)
    assert traffic.hold(0.05) == (True, False)
  for _ in range(60):
    traffic.move(30.0, 0.0, 0.05)
    held = traffic.hold(0.05)
  assert held == (False, False)


# The lines behind us

def test_lines_are_carried_backward():
  road = RoadBehind()
  assert road.seen_backward((-2.7, 0.0)) is None
  for _ in range(400):
    road.move(25.0, 0.0, 0.05)
    road.add([[5.4, 0.9], [1.6, 0.9], [-2.0, 0.9], [-5.6, 0.9]], [[6.0, 0.3], [-9.0, 0.3]])
  drawn, sure, edges, _, _, _ = road.seen_backward((-2.7, 0.0))
  near = MODEL_X < 60
  # Seen backward our right is the left, and the lines are counted from there
  for number, wanted in enumerate((5.6, 2.0, -1.6, -5.4)):
    assert abs(drawn[number][near] - wanted).max() < 0.05 and sure[number] > 0.8
  assert abs(edges[0][near] - 9.0).max() < 0.05 and abs(edges[1][near] + 6.0).max() < 0.05


# Into the 3D view

def followed(speed, turns, cars, seconds, seen=lambda at, x: x < -4.0, lane=None):
  """A tracker that is told of a car while the rear camera sees it. ``cars(at)`` is where it truly is: x, y, yaw, its speed."""
  tracker, dt = Tracker(), 0.05
  for step in range(round(seconds / dt)):
    at = step * dt
    turn = turns(at)
    tracker.move(speed, turn, dt)
    if lane is not None:
      tracker.lane = (*lane(at), tracker.clock)
    x, y, yaw, v = cars(at)
    told = [car(x, y, v * math.cos(yaw), yaw=yaw, vy=v * math.sin(yaw))] if seen(at, x) else []
    tracker.from_behind(told, SEES, 0.0, turn)
    yield at, (x, y), tracker.result()


def test_an_overtaking_car_goes_past_us_on_its_own_lane():
  names = set()
  for at, (x, y), result in followed(30.0, lambda at: 0.0, lambda at: (-40 + 6 * at, 3.5, 0.0, 36.0), 7.5):
    if at > 0.3:
      assert len(result) == 1, at
      names.add(result[0]["id"])
      assert abs(result[0]["x"] - x) < 0.8 and abs(result[0]["y"] - y) < 0.5
  assert len(names) == 1


def test_beside_us_it_takes_the_curve_too():
  bend, speed = 0.004, 30.0

  def where(at):
    along = -22 + 5.0 * at
    return along, 3.5 + bend * along ** 2 / 2, bend * along, 35.0
  worst = 0.0
  for at, (_, y), result in followed(speed, lambda at: bend * speed, where, 5.5, lane=lambda at: (0.0, bend)):
    if at > 0.3:
      assert len(result) == 1, at
      worst = max(worst, abs(result[0]["y"] - y))
  assert worst < 0.9


def test_beside_us_it_keeps_its_lane_while_we_change_ours():
  """We turn a little and back. The car two lanes over, out of every camera's sight, does not turn with us."""
  speed, slant = 30.0, 0.03

  def heading(at):
    return slant * math.sin(math.pi * min(max((at - 2.0) / 3.0, 0.0), 1.0))

  def aside(at):  # how far we have come to the left
    return speed * sum(math.sin(heading(step * 0.01)) * 0.01 for step in range(int(at / 0.01)))

  def where(at):
    angle = heading(at)
    along, off = -4.5 + min(at, 2.0) * 1.5, 7.2 - aside(at)
    return along * math.cos(angle) + off * math.sin(angle), off * math.cos(angle) - along * math.sin(angle), -angle, 31.5 if at < 2 else 30.0
  for at, (_, y), result in followed(speed, lambda at: (heading(at + 0.05) - heading(at)) / 0.05, where, 5.5, seen=lambda at, x: at < 1.5,
                                     lane=lambda at: (-heading(at), 0.0)):
    if at > 0.3:
      assert len(result) == 1, at
      assert abs(result[0]["y"] - y) < 0.9, at


def test_who_falls_back_out_of_the_cameras_sight_is_gone_when_it_should_be_seen():
  found = [len(result) for _, _, result in followed(30.0, lambda at: 0.0, lambda at: (-10 - 3 * at, 0.0, 0.0, 27.0), 4.0, seen=lambda at, x: at < 1.0)]
  assert found[15] == 1 and found[-1] == 0


def test_no_car_is_told_twice():
  """It is known from the front camera's side already, and now the rear camera tells of it."""
  tracker = Tracker()
  for _ in range(40):
    tracker.move(30.0, 0.0, 0.05)
    tracker.from_behind([car(-8.0, 3.5, 30.0, number=1)], SEES, 0.0, 0.0)
  first = tracker.result()[0]["id"]
  for _ in range(20):  # its program was opened again and counts anew
    tracker.move(30.0, 0.0, 0.05)
    tracker.from_behind([car(-8.0, 3.5, 30.0, number=77)], SEES, 0.0, 0.0)
  assert [one["id"] for one in tracker.result()] == [first]


# On the car's screen

def test_what_the_screen_says():
  now = 100.0
  assert status.words(None, now) == ("starting", False)
  assert status.words({"connected": False, "over": None, "sees": False, "at": 99.0}, now) == ("waiting for the computer", True)
  assert status.words({"connected": True, "over": "cable", "sees": True, "at": 99.0}, now) == ("on, over the cable", False)
  assert status.words({"connected": True, "over": "cable", "sees": False, "at": 99.0}, now) == ("no pictures", True)
  assert status.words({"connected": True, "over": "cable", "sees": True, "at": 9.0}, now) == ("starting", False)
  assert status.words({"at": "x"}, now) == ("starting", False)
  assert status.StatusFeed("/nowhere").read(now) == ("starting", False)


def test_it_loads_nothing_large_before_somebody_calls():
  """It runs all the time while it is switched on."""
  code = "import sys, openpilot.starpilot.pine.rear.receiver; print([name for name in ('numpy', 'cv2', 'capnp') if name in sys.modules])"
  done = subprocess.run([os.sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)})
  assert done.stdout.strip() == "[]", done.stderr

