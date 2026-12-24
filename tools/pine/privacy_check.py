#!/usr/bin/env python3
"""Keeps personal information out of this fork: recordings, logs, places, names, addresses, keys.

  python3 tools/pine/privacy_check.py              # what is about to be committed, and everything PINE added so far
  python3 tools/pine/privacy_check.py --range A..B # every version of every file in these commits, and their messages
  python3 tools/pine/privacy_check.py --install    # run it by itself before every commit and push from this clone

What StarPilot and openpilot brought along is not looked at again: only what differs from the BASE commit is.
A list of your own private words (your Wi-Fi's name, street, comma's name, e-mail), one per line, can stand in
~/.config/pine/private_words. It never leaves your computer, and none of those words gets into a commit.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import os
from pathlib import Path
import re
import subprocess
import sys

BASE = "9fdc495b6b68f52683e051dc82eeb035dceef734"  # StarPilot testing, where PINE begins
WORDS = Path(os.environ.get("PINE_PRIVATE_WORDS") or Path.home() / ".config/pine/private_words")
ALLOW = "privacy: made up"  # on a line whose value looks private and is not
LARGEST = 64_000_000

RECORDINGS = re.compile(
  r"(?i)(?:^|/)(?:[rq]log(?:\.\w+)?|[\w.]*\.(?:rlog|qlog|hevc|h265|h264|ts|mp4|mov|avi|mkv|webm|heic|dng|gpx|kml|kmz|pcap|jsonl|sqlite3?|db|pem|key|p12)|"
  + r"(?:f|d|e|q)camera\.\w+|swaglog[\w.]*|bootlog[\w.]*|id_(?:rsa|ed25519)\w*|\.env|private_words|home_wifi\.json|config\.pbtxt|[\w-]*token)$"
)
PHOTO = re.compile(r"(?i)\.(?:jpe?g|png|webp|tiff?)$")
KNOWN_PHOTOS = re.compile(r"^docs/pine/")  # drawn by tools/pine/pictures.py from made-up roads
# Made-up places in tests: the Las Vegas Strip (as StarPilot's own tests), and corners of whole-degree cells.
PLACES = ((36.1147, -115.1728, 0.06),)
MAIL_ALLOWED = re.compile(
  r"(?i)@(?:users\.noreply\.github\.com|anthropic\.com|example\.(?:com|org|net)|errors\.invalid|noreply\.github\.com|github\.com)$|^git@"
)

CHECKS = (
  ("a Mapbox or web token", re.compile(rb"\b(?:pk|sk|tk)\.eyJ[\w-]{20,}\.[\w-]{10,}|\beyJ[\w-]{16,}\.[\w-]{16,}\.[\w-]{10,}")),
  (
    "an access key",
    re.compile(rb"\bgh[opusr]_[A-Za-z0-9]{30,}|\bgithub_pat_\w{30,}|\bAKIA[A-Z0-9]{16}\b|\bAIza[\w-]{35}|\bxox[abprs]-[\w-]{10,}|\bsk-[\w-]{20,}"),
  ),
  ("a private key", re.compile(rb"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----\s+[A-Za-z0-9+/]{40}")),
  ("a comma's name (dongle ID)", re.compile(rb"\b(?=[0-9]*[a-f])(?=[a-f]*[0-9])[0-9a-f]{16}(?=[|/_][0-9a-f]{8}--)")),
  ("a car's VIN", re.compile(rb"\b(?=[A-HJ-NPR-Z]*[0-9])(?:[1-5]|[JKLSVWYZ])[A-HJ-NPR-Z0-9]{10}[0-9]{6}\b")),
  (
    "a radio's address",
    re.compile(
      rb"\b(?!(?:00:){5}|(?:ff:){5}|(?:([0-9a-f]{2}):(?:\1:){3})|aa:bb:cc|02:00:00|01:23:45|11:22:33|de:ad:be)[0-9a-f]{2}(?::[0-9a-f]{2}){5}\b", re.IGNORECASE
    ),
  ),
)
ROUTE = re.compile(rb"\b[0-9a-f]{8}--([0-9a-f]{10})\b")
MADE_UP_ROUTES = (b"ab12cd34ef", b"0123456789", b"0000000000", b"aaaaaaaaaa", b"abcdef0123")
MAIL = re.compile(rb"\b[A-Za-z0-9][\w.+-]*@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+\b")
PLACE = re.compile(rb"(?<![\w.])(-?\d{1,2}\.\d{4,}),?\s+(-?\d{1,3}\.\d{4,})(?![\w.])")
PUBLIC_IP = re.compile(rb"(?<![\w.\-])(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?![\w.\-])")


def git(*arguments: str) -> bytes:
  return subprocess.run(["git", "-c", "core.quotepath=off", *arguments], check=True, capture_output=True).stdout


def private_words() -> list[bytes]:
  try:
    lines = WORDS.read_text().splitlines()
  except OSError:
    return []
  return [line.strip().lower().encode() for line in lines if len(line.strip()) >= 3 and not line.startswith("#")]


def _documentation(address: tuple[int, ...]) -> bool:
  a, b, c, _ = address
  return (
    max(address) > 255
    or a in (0, 10, 127, 255)
    or a >= 224
    or (a, b) in ((192, 168), (169, 254))
    or a == 172
    and 16 <= b < 32
    or a == 100
    and 64 <= b < 128
    or (a, b, c) in ((192, 0, 2), (198, 51, 100), (203, 0, 113))
    or address in ((8, 8, 8, 8), (1, 1, 1, 1))
    or a < 10
  )  # versions look like addresses too


def line_problems(line: bytes) -> Iterator[str]:
  if ALLOW.encode() in line:
    return
  for name, pattern in CHECKS:
    if pattern.search(line):
      yield name
  if any(found[1] not in MADE_UP_ROUTES for found in ROUTE.finditer(line)):
    yield "the name of a recorded drive"
  if any(not MAIL_ALLOWED.search(found[0].decode()) for found in MAIL.finditer(line)):
    yield "an e-mail address"
  for found in PLACE.finditer(line):
    latitude, longitude = float(found[1]), float(found[2])
    if (
      abs(latitude) <= 90
      and 1 < abs(longitude) <= 180
      and abs(latitude) > 1
      and not any(abs(latitude - y) <= r and abs(longitude - x) <= r for y, x, r in PLACES)
    ):
      yield "a place on the map"
  if any(not _documentation(tuple(int(part) for part in found.groups())) for found in PUBLIC_IP.finditer(line)):
    yield "an internet address"


def problems(path: str, data: bytes, words: list[bytes]) -> Iterator[tuple[int, str]]:
  """(line, what is wrong) of one file; line 0 is the file itself."""
  if RECORDINGS.search(path):
    yield 0, "a kind of file that holds recordings, logs or keys"
  if len(data) > LARGEST:
    yield 0, "too large to be looked at"
    return
  lowered = data.lower()
  for number, word in enumerate(words):
    if word in lowered or word in lowered.replace(b"\0", b""):
      yield 0, f"private word number {number + 1} of your list"
  if PHOTO.search(path):
    if b"Exif" in data[:4096] or b"eXIf" in data or b"GPSLatitude" in data:
      yield 0, "a picture that still says where or with what it was taken"
    if not KNOWN_PHOTOS.search(path):
      yield 0, "a picture that is not in docs/pine"
    return
  if b"\0" in data[:8000]:
    for name, pattern in CHECKS[:3]:
      if pattern.search(data):
        yield 0, name
    return
  for number, line in enumerate(data.splitlines(), 1):
    if len(line) < 20_000:
      for name in line_problems(line):
        yield number, name


def base_known() -> bool:
  return subprocess.run(["git", "cat-file", "-e", f"{BASE}^{{commit}}"], capture_output=True).returncode == 0


def changed_lines(before: str, after: str, path: str) -> set[int] | None:
  """Lines PINE itself wrote in a file that StarPilot already had, or None for a file of its own."""
  arguments = [*(["--cached", before] if after == "INDEX" else [before, after])]
  text = git("diff", "--no-renames", "--unified=0", "--text", *arguments, "--", path)
  if b"\nnew file mode" in text[:400]:
    return None
  found: set[int] = set()
  for match in re.finditer(rb"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", text, re.MULTILINE):
    found.update(range(int(match[1]), int(match[1]) + int(match[2] or 1)))
  return found


def check(before: str, after: str, words: list[bytes], label: str = "") -> list[str]:
  arguments = ["--cached", before] if after == "INDEX" else [before, after]
  found = []
  for path in git("diff", "--name-only", "--no-renames", "--diff-filter=ACMT", "-z", *arguments).decode().split("\0"):
    if not path:
      continue
    data = git("show", f":{path}" if after == "INDEX" else f"{after}:{path}")
    issues = list(problems(path, data, words))
    if not issues:
      continue
    own = changed_lines(before, after, path)
    found += [f"{label}{path}{f':{line}' if line else ''}: {what}" for line, what in issues if own is None or line in own or line == 0 and "word" in what]
  return found


def check_commits(span: str, words: list[bytes]) -> list[str]:
  found = []
  for commit in git("rev-list", "--reverse", span).decode().split():
    short = commit[:9]
    message = git("show", "-s", "--format=%an%n%ae%n%cn%n%ce%n%B", commit)
    found += [f"{short} (author or message): {what}" for _, what in problems("message", message, words)]
    found += check(f"{commit}^", commit, words, f"{short} ")
  return found


def install() -> None:
  hooks = Path(__file__).resolve().parent / "hooks"
  git("config", "core.hooksPath", str(hooks))
  WORDS.parent.mkdir(parents=True, exist_ok=True)
  if not WORDS.exists():
    WORDS.write_text("# One private word per line: your Wi-Fi's name, your street, your comma's name, your e-mail.\n")
    WORDS.chmod(0o600)
  print(f"Every commit and push from this clone is checked now. Your private words: {WORDS}")


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--range", help="commits to look at one by one, as A..B")
  parser.add_argument("--install", action="store_true")
  options = parser.parse_args()
  os.chdir(git("rev-parse", "--show-toplevel").decode().strip())
  if options.install:
    install()
    return 0
  words = private_words()
  if options.range:
    found = check_commits(options.range, words)
  else:
    if not base_known():
      print(f"The commit PINE begins at is not in this clone: git fetch origin {BASE}", file=sys.stderr)
      return 2
    found = check(BASE, "INDEX", words)
  for line in found:
    print(line)
  if found:
    print(f"\n{len(found)} possible leaks. Take them out, or write '{ALLOW}' on a line whose value is invented.", file=sys.stderr)
  return bool(found)


if __name__ == "__main__":
  sys.exit(main())
