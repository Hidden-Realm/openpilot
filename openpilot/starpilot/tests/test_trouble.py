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


def test_what_was_noted_before_the_comma_knew_the_time_gets_the_right_one(tmp_path, monkeypatch):
  monkeypatch.setattr(trouble, "starpilot_storage_root", lambda: tmp_path)

  def note(when, up, boot):
    trouble.write({"when": when, "up": up, "boot": boot, "what": "x"})
  note("2030-02-01 10:59:00", 50, "aaaa")
  note("2030-02-01 10:59:20", 70, "aaaa")
  note("2030-06-10 17:00:00", 3670, "aaaa")
  note("2030-02-01 10:58:50", 40, "bbbb")  # never told the time
  note("2030-02-01 10:58:40", 30, "cccc")
  note("2030-06-11 08:00:00", 30, "dddd")
  assert [line["when"] for line in trouble.lines()] == [
    "2030-06-10 15:59:40", "2030-06-10 16:00:00", "2030-06-10 17:00:00", "2030-02-01 10:58:50", "2030-02-01 10:58:40", "2030-06-11 08:00:00"]
  # the start that goes on now
  monkeypatch.setattr(trouble, "this_start", lambda: "cccc")
  monkeypatch.setattr(trouble.time, "time", lambda: time.mktime((2030, 6, 10, 20, 0, 0, 0, 0, -1)))
  monkeypatch.setattr(trouble.time, "monotonic", lambda: 3630.0)
  assert trouble.lines()[4]["when"] == "2030-06-10 19:00:00" and trouble.lines()[3]["when"] == "2030-02-01 10:58:50"
