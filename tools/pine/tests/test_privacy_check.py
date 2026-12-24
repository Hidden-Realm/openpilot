"""The check that keeps personal information out of the fork. Values are put together here, so that it does not find itself."""

import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "privacy_check.py"
spec = importlib.util.spec_from_file_location("privacy_check", SCRIPT)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


@pytest.mark.parametrize(
  "parts, what",
  [
    (("token = '", "pk", ".eyJ1Ijoic29tZWJvZHkiLCJhIjoiY2x4", ".Zm9vYmFyYmF6cXV4", "'"), "token"),
    (("ghp", "_", "a1B2" * 9), "access key"),
    (("ROUTE = '0000000b--", "9f13039e", "bf'"), "recorded drive"),
    (("4f0a1b2c", "3d4e5f60", "|0000001a--0123456789"), "dongle"),
    (("somebody", "@", "gmail.com"), "e-mail"),
    (("at 40.", "74821, -73.", "98563"), "place"),
    (("HOME = 40.", "7482, -73.", "9856"), "place"),
    (("vin 1HGCM", "82633A", "004352"), "VIN"),
    (("mac 3c:28:", "6d:9e:", "01:7b"), "radio"),
    (("server 73.", "14.201.", "9"), "internet"),
  ],
)
def test_private_values_are_found(parts, what):
  assert any(what in name for name in check.line_problems("".join(parts).encode()))


@pytest.mark.parametrize(
  "line",
  [
    "0000000d--ab12cd34ef",
    "HERE = 36.1147, -115.1728",
    "listen on 0.0.0.0, 127.0.0.1 or 192.168.1.23",
    "noreply@anthropic.com",
    "speeds 12.3456, 0.98765",
    "9fdc495b6b68f52683e051dc82eeb035dceef734",
    "http://172.31.254.1:8090",
    "version 3.12.4.1",
  ],
)
def test_what_code_is_full_of_is_left_alone(line):
  assert not list(check.line_problems(line.encode()))


@pytest.mark.parametrize(
  "path", ["tests/rlog.zst", "a/qlog", "x/fcamera.hevc", "drive.mp4", "docs/pine/trip.webm", "home_wifi.json", "keys/id_rsa", "seen.jsonl"]
)
def test_recordings_and_logs_never_belong_here(path):
  assert list(check.problems(path, b"x", []))


def test_pictures_only_from_the_drawing_tool_and_without_where_they_were_taken():
  assert list(check.problems("docs/me.png", b"\x89PNG", [])) and not list(check.problems("docs/pine/road.png", b"\x89PNG", []))
  assert list(check.problems("docs/pine/road.jpg", b"\xff\xd8\xff\xe1..Exif\0\0", []))


def test_a_commit_with_a_private_word_is_stopped_even_when_a_later_one_takes_it_out(tmp_path, monkeypatch):
  def git(*arguments):
    return subprocess.run(
      ["git", "-c", "user.name=a", "-c", "user.email=a@example.com", *arguments], cwd=tmp_path, check=True, capture_output=True, text=True
    ).stdout.strip()

  git("init", "-q")
  (tmp_path / "file").write_text("one\n")
  git("add", ".")
  git("commit", "-qm", "start")
  start = git("rev-parse", "HEAD")
  for text in ("wifi = 'Maple House'\n", "wifi = ''\n"):
    (tmp_path / "file").write_text(text)
    git("commit", "-qam", "change")
  words = tmp_path / "words"
  words.write_text("# mine\nmaple house\n")
  run = subprocess.run(
    [sys.executable, str(SCRIPT), "--range", f"{start}..HEAD"],
    cwd=tmp_path,
    capture_output=True,
    text=True,
    env={"PATH": "/usr/bin:/bin:/usr/local/bin", "PINE_PRIVATE_WORDS": str(words), "HOME": str(tmp_path)},
  )
  assert run.returncode == 1 and "private word number 1" in run.stdout and "maple" not in run.stdout.lower()
