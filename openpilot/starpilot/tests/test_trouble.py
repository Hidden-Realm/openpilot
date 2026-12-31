import json
import time

from openpilot.starpilot import trouble


def test_kept_in_order_and_never_too_much(tmp_path, monkeypatch):
  monkeypatch.setattr(trouble, "starpilot_storage_root", lambda: tmp_path)
  monkeypatch.setattr(trouble, "LARGEST", 2000)
  for number in range(100):
    trouble.write(trouble.entry("Lane Keep Is Off", number=number, odd=object))
  assert sum(file.stat().st_size for file in tmp_path.iterdir()) < 5000
  assert [line["number"] for line in trouble.lines()][-3:] == [97, 98, 99]
  (tmp_path / "trouble.jsonl").write_text('{"half": \n[1]\n' + json.dumps({"what": "x"}) + "\n")
  assert trouble.lines()[-1] == {"what": "x"}


def test_a_note_is_written_by_another_thread(tmp_path, monkeypatch):
  monkeypatch.setattr(trouble, "starpilot_storage_root", lambda: tmp_path)
  trouble.note("Display restarted", code=-9)
  end = time.monotonic() + 5
  while not trouble.lines() and time.monotonic() < end:
    time.sleep(.01)
  assert trouble.lines()[0]["what"] == "Display restarted" and trouble.lines()[0]["code"] == -9


def test_a_full_disk_stops_nothing(monkeypatch, tmp_path):
  (tmp_path / "file").write_text("")
  monkeypatch.setattr(trouble, "starpilot_storage_root", lambda: tmp_path / "file")
  trouble.write(trouble.entry("x"))
  assert trouble.lines() == []
