"""Listens for the rear camera's computer, and tells the rest of the comma what it sees.

It runs while the rear camera is switched on and does next to nothing until a computer calls (``protocol``). Then it

* writes what the computer sees to a small file in memory, where the 3D view's camera reader finds it (``behind``),
* tells lane changes that would begin by themselves whether something is beside us or comes up fast (``traffic``, ``../beside``),
* tells the computer twenty times a second how the car moves, which lane lines the driving model sees and how that model is
  doing, so that the computer's detector can make room for it on a shared graphics card.

One computer at a time; a new one takes over from the last. Nothing that comes in is trusted to be what it should be.
"""

from __future__ import annotations

from collections.abc import Callable
import json
import math
import os
import secrets
import select
import socket
import time

from openpilot.starpilot.pine.beside import BEHIND, tell
from openpilot.starpilot.pine.rear import choices, protocol
from openpilot.starpilot.pine.rear.lines import CableLine, SocketLine
from openpilot.starpilot.pine.rear.traffic import Traffic

SEEN = "/dev/shm/pine_rear"  # the newest report, for the 3D view's camera reader
STATUS = "/dev/shm/pine_rear_status"  # for people: what this does now
EVERY = 0.05  # s
LANES_EVERY = 4  # of those
QUIET = 3.0  # s without a word after which a computer is gone
PATIENCE = 5.0  # s it has to say who it is
WRONG_WAIT = 2.0  # s before the next one may try, after a wrong code
SMALL_CORES = {0, 1, 2, 3}


def write(path: str, text: str) -> None:
  try:
    with open(path + ".new", "w") as file:
      file.write(text)
    os.replace(path + ".new", path)
  except OSError:
    pass


def behind(now: float, last: float = 0.0, path: str = SEEN) -> dict | None:
  """A report newer than ``last``, both in this comma's monotonic seconds; ``at`` in it is when its picture was taken."""
  try:
    if os.stat(path).st_size > protocol.LONGEST:
      return None
    with open(path) as file:
      report = json.load(file)
    return report if report["told"] > last and now - report["told"] < 1.0 else None
  except (OSError, ValueError, KeyError, TypeError):
    return None


class Computer:
  """Whoever calls over one of the lines."""

  def __init__(self, line, code: Callable[[], str], now: float):
    self.line, self._code = line, code
    self.nonce = ""
    self.reader = protocol.Reader(line.strict)
    self.known = False
    self.app = ""
    self.began = self.heard = now

  def hear(self, now: float) -> list[dict]:
    """What it has to tell, once it is known. Raises OSError or ValueError when it is to be sent away."""
    told = []
    for message in self.reader.feed(self.line.hear()):
      self.heard = now
      if not message:
        continue  # the end of what an earlier program left unfinished
      if message.get("hello") is not None:
        self._greet(message)  # also in the middle: on the cable its program may have started anew
      elif self.known:
        told.append(message)
      elif message.get("proof") is not None and self.nonce:
        if not protocol.proven(self._code(), self.nonce, message["proof"]):
          self.line.say({"no": "code"})
          raise PermissionError("a wrong code")
        self._welcome()
      elif self.line.strict:
        raise ValueError("it did not say hello")
    return told

  def _greet(self, hello: dict) -> None:
    self.app, self.known = "".join(letter for letter in str(hello.get("app", ""))[:40] if letter.isprintable()), False
    if hello["hello"] != protocol.VERSION:
      self.line.say({"no": "version", "pine": protocol.VERSION})
      if self.line.strict:
        raise ValueError("another version")
    elif self.line.over == "cable":
      self._welcome()
    else:
      self.nonce = secrets.token_hex(16)
      self.line.say({"pine": protocol.VERSION, "nonce": self.nonce})

  def _welcome(self) -> None:
    self.known = True
    self.line.say({"pine": protocol.VERSION, "yes": True})


class CarState:
  """What the computer is told about the car. Made only once one calls: most of what it loads is not small."""

  def __init__(self):
    import openpilot.cereal.messaging as messaging
    self.sm = messaging.SubMaster(["carState", "modelV2", "deviceMotion"])
    self._lanes = 0

  def read(self) -> dict:
    sm = self.sm
    sm.update(0)
    car = sm["carState"]
    there = sm.seen["carState"] and sm.alive["carState"]
    speed = float(car.vEgo) if there and math.isfinite(car.vEgo) else 0.0
    reverse = there and str(car.gearShifter) == "reverse"
    spin = sm["deviceMotion"].angularVelocityDevice if sm.seen["deviceMotion"] and sm.alive["deviceMotion"] else None
    rate = -float(spin.z) if spin is not None and spin.valid and math.isfinite(spin.z) else None
    said = {"v": round(-speed if reverse else speed, 3), "w": 0.0, "on": bool(there)}
    model = sm["modelV2"] if sm.seen["modelV2"] and sm.alive["modelV2"] else None
    if model is not None:
      said["ms"], said["drop"], said["big"] = round(model.modelExecutionTime * 1000, 1), round(float(model.frameDropPerc), 1), bool(model.big)
      if rate is None and len(model.orientationRate.z):
        rate = -float(model.orientationRate.z[0])
      self._lanes += 1
      if self._lanes >= LANES_EVERY and len(model.laneLines) == 4 and len(model.roadEdges) == 2 and len(model.laneLines[0].y) == 33:
        self._lanes = 0
        # Just ahead of us they are seen best, and there the computer's camera sees them a moment later.
        said["lanes"] = [[round(-float(line.y[NEAR]), 2), round(float(sure), 2)] for line, sure in zip(model.laneLines, model.laneLineProbs, strict=True)]
        said["edges"] = [[round(-float(edge.y[NEAR]), 2), round(float(spread), 2)] for edge, spread in zip(model.roadEdges, model.roadEdgeStds, strict=True)]
    said["w"] = round(rate, 4) if rate is not None and math.isfinite(rate) else 0.0
    if there:
      said["blink"] = [bool(car.leftBlinker), bool(car.rightBlinker)]
    return said


NEAR = 6  # the driving model's point 6.75 m ahead: 192 (6 / 32)^2


class Receiver:
  def __init__(self, *, port: int = protocol.PORT, bind: str = "0.0.0.0", code: Callable[[], str] = choices.code, car: Callable | None = None,
               cable=None, seen: str = SEEN, status: str = STATUS, beside: str = BEHIND,
               clock: Callable[[], float] = time.monotonic, log: Callable[[str], None] = print):
    self.clock, self.log, self._code = clock, log, code
    self._car_type, self.car = car or CarState, None
    self.seen, self.status, self.beside = seen, status, beside
    self.listening = socket.create_server((bind, port), backlog=4)
    self.listening.setblocking(False)
    self.port = self.listening.getsockname()[1]
    self.asked = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    self.asked.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    self.asked.setblocking(False)
    self.asked.bind((bind, self.port))
    self.cable = cable
    now = clock()
    self.calling: list[Computer] = [] if cable is None else [Computer(cable, code, now)]
    self.computer: Computer | None = None
    self.traffic = Traffic()
    self._next = self._last = now
    self._turn = 0.0
    self._not_before = -1e9
    self._status_at = -1e9
    self.reports, self._reported = 0, -1e9
    self.tell_status()

  # The computer

  def _answer(self) -> None:
    """A computer on the Wi-Fi asks who of everybody here is the comma."""
    try:
      for _ in range(8):
        question, who = self.asked.recvfrom(256)
        if question.startswith(protocol.ASK):
          self.asked.sendto(protocol.ANSWER, who)
    except OSError:
      pass

  def _accept(self, now: float) -> None:
    try:
      sock, _ = self.listening.accept()
    except OSError:
      return
    try:
      if len(self.calling) > 4 or now < self._not_before:
        sock.close()
      else:
        self.calling.append(Computer(SocketLine(sock), self._code, now))
    except OSError:
      sock.close()

  def _send_away(self, computer: Computer, why: object, now: float) -> None:
    computer.line.close()
    if computer in self.calling:
      self.calling.remove(computer)
    if isinstance(why, PermissionError):
      self._not_before = now + WRONG_WAIT
      self.log("rear camera: a computer on Wi-Fi had a wrong code")
    if computer is self.computer:
      self.computer = None
      self.log(f"rear camera: the computer is gone: {why}")
    if computer.line is self.cable:
      self.calling.append(Computer(self.cable, self._code, now))

  def _listen(self, now: float) -> None:
    for computer in [*self.calling, *([self.computer] if self.computer is not None else [])]:
      try:
        computer.line.push()
        messages = computer.hear(now)
        if computer.known and computer is not self.computer:
          self.calling.remove(computer)
          before, self.computer = self.computer, computer
          if before is not None:
            self._send_away(before, "another one called", now)
          self.car = self.car or self._car_type()
          self.log(f"rear camera: {computer.app or 'a computer'} called over {computer.line.over}")
        for message in messages:
          if isinstance(message.get("seen"), dict):
            self._report(message["seen"], now)
        if computer is self.computer and not computer.known:
          raise OSError("it began anew and is not known")
        # The cable's line is always open, and silent when there is nobody.
        if now - computer.heard > QUIET and (computer.known or computer.line.strict) or \
           not computer.known and computer.line.strict and now - computer.began > PATIENCE:
          raise OSError("it went quiet")
      except (OSError, ValueError, RecursionError) as error:
        self._send_away(computer, error, now)

  def _report(self, said: dict, now: float) -> None:
    seen = protocol.clean(said)
    self.reports, self._reported = self.reports + 1, now
    old = seen["old"]
    write(self.seen, json.dumps({**seen, "at": round(now - old, 4), "told": round(now, 4)}, separators=(",", ":")))
    self.traffic.report({**seen, "old": old - (now - self._last)}, self._turn)  # the others are where they were at the last step

  # The car

  def _tell(self, now: float) -> None:
    """Every EVERY seconds while a computer listens: how the car moves, and what is in the way of a lane change."""
    past, self._last = min(now - self._last, 1.0), now
    if self.computer is None or self.car is None:
      self.traffic.cars.clear()
      return
    car = self.car.read()
    self._turn = car["w"]
    self.traffic.move(car["v"], car["w"], past)
    left, right = self.traffic.hold(past)
    tell(left, right, self.beside)
    car["hold"] = [left, right]
    try:
      self.computer.line.say(car, droppable=True)
    except OSError as error:
      self._send_away(self.computer, error, now)

  def tell_status(self) -> None:
    """For the settings page and the car's screen."""
    now = self.clock()
    if now - self._status_at < 1.0:
      return
    self._status_at = now
    cars = len(self.traffic.cars)
    text = json.dumps({"connected": self.computer is not None, "over": None if self.computer is None else self.computer.line.over,
                       "cars": cars, "sees": now - self._reported < 1.5, "at": round(now, 1)})
    write(self.status, text)

  def step(self) -> None:
    now = self.clock()
    lines = [self.listening, self.asked, *(computer.line for computer in self.calling)]
    if self.computer is not None:
      lines.append(self.computer.line)
    idle = self.computer is None and all(computer.line is self.cable for computer in self.calling)
    ready = select.select(lines, [], [], 1.0 if idle else max(self._next - now, 0.0))[0]
    now = self.clock()
    if self.asked in ready:
      self._answer()
    if self.listening in ready:
      self._accept(now)
    self._listen(now)
    if now >= self._next:
      self._next = max(self._next + EVERY, now)
      self._tell(now)
      self.tell_status()

  def close(self) -> None:
    for computer in [*self.calling, *([self.computer] if self.computer is not None else [])]:
      computer.line.close()
    if self.cable is not None:
      self.cable.end()
    self.listening.close()
    self.asked.close()
    for path in (self.seen, self.status, self.beside):
      try:
        os.unlink(path)
      except OSError:
        pass


def main() -> None:
  from openpilot.common.swaglog import cloudlog
  try:
    os.sched_setaffinity(0, SMALL_CORES)
  except (AttributeError, OSError):
    pass
  while True:
    try:
      receiver = Receiver(cable=CableLine(), log=cloudlog.warning)
      break
    except OSError as error:  # the last one's port is not free yet
      cloudlog.warning(f"rear camera: not listening: {error}")
      time.sleep(3.0)
  try:
    while True:
      receiver.step()
  finally:
    receiver.close()


if __name__ == "__main__":
  main()
