"""Takes out of logs what tells who somebody is, where they drive or how to get into their accounts, so that a log
can be posted where strangers read it.

A drive's log keeps only the kinds of messages listed here; everything else is left out, so a new kind of message is
private until somebody has looked at it. Text is searched for what does not belong in public.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from functools import lru_cache
import json
from pathlib import Path
import re
import struct
import subprocess

GONE = "[removed]"
LARGEST = 400_000_000  # bytes of one unpacked log
KEPT = frozenset(
  (
    "sentinel",
    "controlsState",
    "selfdriveState",
    "pandaStates",
    "peripheralState",
    "radarState",
    "extrinsicsCalibration",
    "carState",
    "carControl",
    "carOutput",
    "longitudinalPlan",
    "driverAssistance",
    "vehicleParameters",
    "lateralTorqueParameters",
    "lateralDelay",
    "onroadEvents",
    "modelV2",
    "drivingModelData",
    "narrowRoadCameraState",
    "wideRoadCameraState",
    "narrowRoadEncodeIdx",
    "wideRoadEncodeIdx",
    "managerState",
    "chestnutState",
    "chestnutGpuState",
    "userBookmark",
    "bookmarkButton",
    "alertDebug",
    "starpilotCarState",
    "starpilotLongitudinalPlan",
    "slcVisionObservation",
    "starpilotSteeringTracking",
    "starpilotRadarState",
    "starpilotSelfdriveState",
    "spotMonitorState",
    "starpilotLateralState",
    "aolAxisState",
  )
)
CHANGED = frozenset(("initData", "carParams", "deviceState", "logMessage", "errorLogMessage", "procLog"))
# Settings that say how the comma is set up and nothing about its owner.
SETTINGS = frozenset(
  (
    "AlwaysOnLateral",
    "ExperimentalMode",
    "IsMetric",
    "JetlinkMode",
    "JetlinkSpec",
    "JetlinkModel",
    "GitBranch",
    "GitCommit",
    "Version",
    "OpenpilotEnabledToggle",
    "LongitudinalPersonality",
    "AlphaLongitudinalEnabled",
    "HardwareVersion",
  )
)


def _named(match: re.Match) -> str:
  """Only the value goes, and what was valid JSON stays valid."""
  return match[1] + (f'"{GONE}"' if match[1][0] in "\"'" else GONE)


def _keyed(match: re.Match) -> str:
  """The same where the match begins within the name: whether that is quoted stands before it."""
  if match[2][0] == "\\":  # JSON within a text
    return f'{match[1]}\\"{GONE}\\"'
  words, at = match.string, match.start()
  while at and (words[at - 1].isalnum() or words[at - 1] in "_-"):
    at -= 1
  return match[1] + (f'"{GONE}"' if at and words[at - 1] in "\"'" else GONE)


NUMBER = r"-?\d{1,3}\.\d{3,}"
RULES = (
  (re.compile(r"-----BEGIN [A-Z ]+-----.*?(?:-----END [A-Z ]+-----|\Z)", re.DOTALL), GONE),
  (re.compile(r"\b(?:pk|sk|tk)\.eyJ[\w.\-]+"), GONE),  # Mapbox
  (re.compile(r"\beyJ[\w\-]{8,}(?:\.[\w\-]+){0,2}"), GONE),  # signed web tokens
  (re.compile(r"\bgh[a-z]_\w{16,}|\bgithub_pat_\w{16,}|\bAIza[\w\-]{20,}|\bAKIA[A-Z0-9]{12,}"), GONE),
  (re.compile(r"(?i)\b(bearer|basic|jwt)\s+[\w.\-+/=]{8,}"), GONE),
  (
    # What may stand before the name is not looked for here: trying that from every letter took nine tenths of all the time.
    re.compile(
      r"(?i)((?:token|password|passphrase|passwd|psk|secret|api_?key|access_?key|cookie|private_?key|dongle_?id|serial(?:no|_?number)?|" +
      r"imei|iccid|meid|ssid|email|vin|address_?name)\\*[\"']?\s*[:=]\s*)(\\+\"[^\"\n]*\"|\"[^\"\n]*\"|'[^'\n]*'|[^\s,;}\]&]+)"
    ),
    _keyed,
  ),
  (re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+"), GONE),  # e-mail
  (re.compile(r"\b[0-9A-Fa-f]{2}(?:[:\-][0-9A-Fa-f]{2}){5}\b"), GONE),  # radio addresses
  (re.compile(r"(?<![\w.])(?!127\.|0\.0\.0\.0|255\.|172\.31\.254\.1\b|192\.168\.60\.)(?:\d{1,3}\.){3}\d{1,3}(?![\w.]|:\d+\.)"), GONE),
  (re.compile(r"\b(?:[0-9A-Fa-f]{1,4}:){4,7}[0-9A-Fa-f]{1,4}\b|\bfe80::[0-9A-Fa-f:]+|\b2[0-9A-Fa-f]{3}:[0-9A-Fa-f:]{6,}"), GONE),
  (
    re.compile(
      rf"(?i)([\"']?\b(?:\w*latitude|\w*longitude|lat|lon|lng|position|center|home|destination|origin)[\"']?\s*[:=]\s*)[\[(]?\s*{NUMBER}"
      + rf"(?:\s*,\s*{NUMBER})?\s*[\])]?"
    ),
    _named,
  ),
  (re.compile(rf"(?<![\w.]){NUMBER}\s*,\s*{NUMBER}(?=\s*[\])}}\"'\s]|$)(?!\s*,)"), None),  # a pair that can be a place: see _pair
  (re.compile(r"(?i)\b(?:N|S)\d{1,2}[_/]?(?:E|W)\d{1,3}\b"), GONE),
  (re.compile(r"(?<![\w.])(?=[0-9]*[a-f])[0-9a-f]{16}(?=[|/_]|\b)|\bcomma-[0-9a-f]{8}\b"), GONE),  # a comma's name
  (re.compile(r"\b(?=[A-HJ-NPR-Z0-9]*\d)(?=[A-HJ-NPR-Z0-9]*[A-HJ-NPR-Z])[A-HJ-NPR-Z0-9]{11}\d{6}\b"), GONE),  # VIN
)


def _pair(match: re.Match) -> str:
  """Latitude and longitude have at least four digits after the point; what the car measures rarely comes in such pairs."""
  if match.string[: match.start()].rstrip().endswith(","):
    return match[0]  # the end of a longer list
  first, second = (part.strip() for part in match[0].split(","))
  exact = all(len(part.partition(".")[2]) >= 4 for part in (first, second))
  if not exact or abs(float(first)) > 90 or abs(float(second)) > 180:
    return match[0]
  return f'"{GONE}"' if match.string[match.end() : match.end() + 1] == "]" else GONE


@lru_cache(maxsize=1)
def own_values() -> tuple[str, ...]:
  """This comma's own names, serial numbers, networks and keys, wherever they stand."""
  found: set[str] = set()
  try:
    from openpilot.common.params import Params

    params = Params()
    for key in (
      "DongleId",
      "HardwareSerial",
      "PairingEmail",
      "IMEI",
      "IMEI2",
      "GithubUsername",
      "DeviceName",
      "MapboxToken",
      "MapboxPublicKey",
      "MapboxSecretKey",
    ):
      try:
        value = params.get(key)
      except Exception:
        continue
      found.add((value.decode(errors="ignore") if isinstance(value, bytes) else str(value or "")).strip())
  except Exception:
    pass
  try:
    names = subprocess.run(["nmcli", "-t", "-f", "NAME", "connection", "show"], capture_output=True, text=True, timeout=5, check=True).stdout
    for name in names.splitlines():
      name = name.replace("\\:", ":").strip()
      found |= {name, name.removeprefix("openpilot connection ")} - {"lte", "esim", "Hotspot", "lo"}
  except (OSError, subprocess.SubprocessError):
    pass
  return tuple(sorted((value for value in found if len(value) >= 3), key=len, reverse=True))


def text(value: str, own: Iterable[str] | None = None) -> str:
  for name in own_values() if own is None else own:
    if name in value:
      value = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", GONE, value)
  for rule, put in RULES:
    value = rule.sub(_pair if put is None else put, value)
  return value


def _pieces(raw: bytes):
  """The messages of a log as they stand, without reading them: each begins with the sizes of its segments."""
  at, end = 0, len(raw)
  while at + 8 <= end:
    count = struct.unpack_from("<I", raw, at)[0] + 1
    if count > 512 or at + 4 * (count + 1) > end:
      return
    head = 4 * (count + 1 + (count + 1) % 2)
    size = head + 8 * sum(struct.unpack_from(f"<{count}I", raw, at + 4))
    if at + size > end:
      return
    yield raw[at : at + size]
    at += size


PROGRAM = re.compile(r"[\w.\-/]{1,80}")


def _programs(source, builder) -> None:
  """What each program took of the processor and of the memory. How it was started can hold anything: of that only its own name stays.
  What took next to nothing is left out."""
  kept = [process for process in source.procs if process.memRss > 8e6 or process.cpuUser + process.cpuSystem > 5.0]
  target = builder.init("procLog")
  target.mem = source.mem
  target.cpuTimes = source.cpuTimes
  for new, old in zip(target.init("procs", len(kept)), kept, strict=True):
    for field in PROGRAM_FACTS:
      setattr(new, field, getattr(old, field))
    words = [word for word in old.cmdline if "=" not in word]
    named = next((word for word in words[:4] if word.startswith("openpilot.") and PROGRAM.fullmatch(word)), "")
    if not named and words and Path(words[0]).name.startswith("python"):
      named = next((Path(word).name for word in words[1:4] if word.endswith(".py")), "")
    if named and PROGRAM.fullmatch(named):
      new.cmdline = [named]


PROGRAM_FACTS = ("pid", "ppid", "name", "state", "cpuUser", "cpuSystem", "numThreads", "startTime", "nice", "priority", "processor", "memRss", "memPss",
                 "memPssAnon", "memPssShmem")


def _changed(event, kind: str, own) -> bytes:
  builder = event.as_builder()
  if kind in ("logMessage", "errorLogMessage"):
    setattr(builder, kind, text(getattr(event, kind), own))
  elif kind == "carParams":
    builder.carParams.carVin = ""
  elif kind == "deviceState":
    builder.deviceState.init("networkInfo")
  elif kind == "procLog":
    _programs(event.procLog, builder)
  else:
    data = builder.initData
    data.dongleId = data.bootlogId = ""
    data.init("kernelArgs", 0)
    data.init("commands")
    data.wallTimeNanos = 0
    data.gitRemote = text(data.gitRemote, own)
    kept = [(entry.key, bytes(entry.value)) for entry in event.initData.params.entries if entry.key in SETTINGS]
    rows = data.init("params").init("entries", len(kept))
    for row, (key, value) in zip(rows, kept, strict=True):
      row.key, row.value = key, value
  return builder.to_bytes()


@lru_cache(maxsize=1)
def _kinds() -> tuple[int, dict[int, str]]:
  from openpilot.cereal import log as schema
  node = schema.Event.schema.node
  names = {int(field.discriminantValue): str(field.name) for field in node.struct.fields if field.discriminantValue != 0xffff}
  return int(node.struct.discriminantOffset) * 2, names


def kind_and_time(piece: bytes) -> tuple[str | None, int]:
  """What ``which()`` and ``logMonoTime`` say, straight from the bytes: reading every message to find out takes ten times as long."""
  place, names = _kinds()
  count = struct.unpack_from("<I", piece, 0)[0] + 1
  root = 4 * (count + 1 + (count + 1) % 2)
  pointer, = struct.unpack_from("<Q", piece, root)
  words = pointer >> 32 & 0xffff
  offset = (pointer & 0xffffffff) >> 2
  first = struct.unpack_from("<I", piece, 4)[0]  # words in the first segment
  if pointer & 3 or offset >= 1 << 29 or words * 8 < place + 2 or 1 + offset + words > first:
    from openpilot.cereal import log as schema
    with schema.Event.from_bytes(piece, traversal_limit_in_words=2**62) as event:
      return event.which(), event.logMonoTime
  data = root + 8 * (1 + offset)
  return names.get(struct.unpack_from("<H", piece, data + place)[0]), struct.unpack_from("<Q", piece, data)[0]


def messages(raw: bytes, own: Iterable[str] | None = None) -> Iterator[tuple[str, int, bytes]]:
  """(kind, time, message) of a drive's log without what is private."""
  from openpilot.cereal import log as schema

  own = own_values() if own is None else tuple(own)
  for piece in _pieces(raw):
    try:
      kind, at = kind_and_time(piece)
      if kind in KEPT:
        yield kind, at, piece
      elif kind in CHANGED:
        with schema.Event.from_bytes(piece, traversal_limit_in_words=2**62) as event:
          piece = _changed(event, kind, own)
        yield kind, at, piece
    except Exception:  # a kind of message this version does not know, or a damaged one
      continue


def log(raw: bytes, own: Iterable[str] | None = None) -> bytes:
  """A drive's log without what is private."""
  return b"".join(piece for _, _, piece in messages(raw, own))


def unpacked(path: Path) -> bytes:
  """A drive's log as it was written. ValueError when it is too large or damaged."""
  if path.stat().st_size > LARGEST:
    raise ValueError("Too large to clean")
  raw = path.read_bytes()
  if path.suffix == ".zst":
    import zstandard

    with zstandard.ZstdDecompressor().stream_reader(raw) as reader:
      try:
        return b"".join(iter(lambda: reader.read(1 << 20), b""))
      except zstandard.ZstdError as error:
        raise ValueError(str(error)) from error
  if path.suffix == ".bz2":
    import bz2

    return bz2.decompress(raw)
  return raw


def _reports(raw: str) -> str:
  """What PINE's camera reader reported, without the names of streets."""

  def bare(value):
    if isinstance(value, dict):
      return {key: bare(item) for key, item in value.items() if key not in ("name", "names", "ref", "at", "lat", "lon", "latitude", "longitude")}
    return [bare(item) for item in value] if isinstance(value, list) else value

  rows = []
  for line in raw.splitlines():
    try:
      rows.append(json.dumps(bare(json.loads(line)), separators=(",", ":")))
    except ValueError:
      continue
  return "\n".join(rows) + "\n"


def words(name: str, raw: bytes, own: Iterable[str] | None = None) -> bytes:
  """A text log, cleaned. ValueError when it is none."""
  if name.startswith("system/"):
    raw = raw.replace(b"\0", b"")  # what was not written yet when the power went away
  if b"\0" in raw[:4096]:
    raise ValueError("Not a text")
  found = raw.decode(errors="replace")
  return text(_reports(found) if name.endswith(".jsonl") else found, own).encode()


def file(path: Path, own: Iterable[str] | None = None) -> bytes:
  """One file of a drive, cleaned, in the same format. ValueError when it cannot be: it is left out then, never sent as it is."""
  if path.name.startswith(("qlog", "rlog")):
    raw = log(unpacked(path), own)
    if path.suffix == ".zst":
      import zstandard

      return zstandard.ZstdCompressor(level=3).compress(raw)
    if path.suffix == ".bz2":
      import bz2

      return bz2.compress(raw)
    return raw
  if path.stat().st_size > LARGEST:
    raise ValueError("Too large to clean")
  return words(path.name, path.read_bytes(), own)
