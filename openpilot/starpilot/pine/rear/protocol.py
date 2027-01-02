"""What the rear camera's computer and the comma say to each other: one JSON document on each line, both ways.

It goes through Jetlink's USB cable, which has an interface of its own for this beside Jetlink's (jetlink-root.sh gadget --rear), or
over Wi-Fi by TCP. The computer says hello. On the cable, where there is only one computer, that is enough; on Wi-Fi the comma sends a
number, and the computer proves with it that it knows the code the comma shows, without telling it. Then each side just tells
what it knows many times a second; nothing is asked and nothing is answered, so a lost or late message costs nothing.

Both ends use this file, and it uses only Python's own library. What the comma hears goes through ``clean`` before anything reads it.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import secrets

VERSION = 1
PORT = 5597
DEVICE = "/dev/mtp_usb"  # the comma's end of the interface on the cable
GUID = "{B7C54A0E-61D2-4E0B-9F3A-2D9C6E1F8A47}"  # what Windows finds the other end by (jetlink-root.sh has it too)
ASK, ANSWER = b"PINE rear camera?", b"PINE comma"  # the computer's question to everybody on a Wi-Fi, and the comma's answer
LONGEST = 1 << 16  # bytes in a line
KINDS = ("car", "pickup", "van", "truck", "bus", "motorcycle", "bicycle", "person")
MOST_CARS, MOST_LINES = 32, 8
LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # none that look alike
CODE_LENGTH = 8


def new_code() -> str:
  return "".join(secrets.choice(LETTERS) for _ in range(CODE_LENGTH))


def spoken(code: str) -> str:
  """As it is shown."""
  return f"{code[:4]}-{code[4:]}"


def plain(code: str) -> str:
  """A typed code without what people add to it."""
  return "".join(letter for letter in code.upper() if letter in LETTERS)


def proof(code: str, nonce: str) -> str:
  return hmac.new(plain(code).encode(), nonce.encode(), hashlib.sha256).hexdigest()


def proven(code: str, nonce: str, said) -> bool:
  return isinstance(said, str) and bool(code) and hmac.compare_digest(proof(code, nonce).encode(), said.encode("utf-8", "replace"))


def pack(message: dict) -> bytes:
  return json.dumps(message, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def packet(message: dict) -> bytes:
  """The same for the cable, where a transfer ends with a packet that is not full: no message may fill its last one."""
  data = pack(message)
  return data if len(data) % 512 else data + b"\n"


class Reader:
  """Messages out of a stream of bytes. On the cable a stream may begin in the middle of a message: what is none there is passed over."""

  def __init__(self, strict: bool = True):
    self._held, self._strict = b"", strict

  def feed(self, data: bytes) -> list[dict]:
    """The whole messages in it. Raises ValueError at something that is none, when strict."""
    *lines, self._held = (self._held + data).split(b"\n")
    if len(self._held) > LONGEST:
      lines.append(self._held)
      self._held = b""
    messages = []
    for line in lines:
      if len(line) > LONGEST:
        if self._strict:
          raise ValueError("a line that never ends")
        continue
      try:
        if line.strip():
          message = json.loads(line)
          if not isinstance(message, dict):
            raise ValueError("not a message")
          messages.append(message)
      except (ValueError, RecursionError) as error:
        if self._strict:
          raise ValueError(str(error)) from error
    return messages


def number(value, least: float, most: float) -> float:
  """Raises ValueError for anything that is no number between the two."""
  if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not least <= value <= most:
    raise ValueError(f"not between {least} and {most}")
  return float(value)


def clean(seen: dict) -> dict:
  """A report of the rear camera, with everything in it where it may be; what is not is left out. In meters from the comma, x ahead
  (so behind the car it is below zero) and y to the left, speeds over the ground.

  ``cars``: number, kind, x, y, which way it points, speed along x and y, whether it moves, its size against a usual one.
  ``lines``: which of the driving model's lines it is counted from, how far to the left of that, its style, dash spacing and phase.
  ``sees``: where the camera is, and how far to each side of straight back it sees."""
  result: dict = {"old": number(seen.get("old", 0.0), 0.0, 5.0), "cars": [], "lines": []}
  cars, lines, sees = seen.get("cars"), seen.get("lines"), seen.get("sees")
  for car in cars[:MOST_CARS] if isinstance(cars, list) else ():
    try:
      number_, kind, x, y, yaw, vx, vy, moving, scale = car
      if kind not in KINDS:
        continue
      result["cars"].append([int(number(number_, 0, 1 << 40)), kind, number(x, -200.0, 60.0), number(y, -60.0, 60.0), number(yaw, -7.0, 7.0),
                             number(vx, -90.0, 90.0), number(vy, -90.0, 90.0), bool(moving), number(scale, 0.5, 2.0)])
    except (TypeError, ValueError):
      continue
  for line in lines[:MOST_LINES] if isinstance(lines, list) else ():
    try:
      base, offset, style, period, phase = line
      result["lines"].append([int(number(base, 0, 3)), number(offset, -20.0, 20.0), None if style is None else int(number(style, 0, 31)),
                              number(period, 1.0, 40.0), number(phase, -1e9, 1e9)])
    except (TypeError, ValueError):
      continue
  try:
    x, y, half = sees if isinstance(sees, list) else ()
    result["sees"] = [number(x, -12.0, 3.0), number(y, -3.0, 3.0), number(half, 0.1, 1.6)]
  except (TypeError, ValueError):
    result["sees"] = None
  return result
