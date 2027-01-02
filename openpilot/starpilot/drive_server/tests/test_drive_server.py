"""The drive server: when the car counts as parked, who may ask, what they get, and when videos are made."""
from concurrent.futures.process import BrokenProcessPool
import http.client
import io
import json
import os
import signal
from types import SimpleNamespace
import threading
import zipfile

import pytest
import zstandard

from openpilot.cereal import messaging
from openpilot.starpilot.drive_server import bundle, compare, drives, places, reach, server, small
from openpilot.starpilot.drive_server.packed import Archive, Item, Same
from openpilot.starpilot.pine import settings
from openpilot.starpilot.drive_server.parked import STILL_SECONDS, Parked

NEW, OLD = "0000000d--ab12cd34ef", "0000000c--ab12cd34ef"


# Parked

class Messages(dict):
  def __init__(self, started=True, speed=0.0, brake=False, **car):
    super().__init__(deviceState=SimpleNamespace(started=started), carState=SimpleNamespace(vEgo=speed, parkingBrake=brake, gearShifter="park", **car))
    self.seen = self.alive = {"deviceState": True, "carState": True}

  def update(self, _timeout):
    pass


class Home:
  def is_home(self, name):
    return name == "home"

  def parked_on(self, name, seconds):
    pass

  came_along = parked_on


def after(messages, wifi="", seconds=STILL_SECONDS + 1):
  clock = [0.0]
  parked = Parked(sm=messages, wifi=lambda: wifi, clock=lambda: clock[0], home=Home())
  parked()
  clock[0] = seconds
  return parked()


def test_parked_means_off_or_the_parking_brake_or_standing_at_home_and_never_the_gear():
  assert after(Messages(started=False))
  assert after(Messages(brake=True))
  assert after(Messages(), wifi="home")
  assert not after(Messages())  # its gear says park
  assert not after(Messages(), wifi="somewhere else")
  assert not after(Messages(speed=2.0, brake=True)) and not after(Messages(speed=2.0), wifi="home")
  assert not after(Messages(brake=True), seconds=STILL_SECONDS - 1)  # a moment at a light


def test_the_comma_learns_its_home_while_the_car_is_off_and_knows_a_hotspot_by_its_coming_along():
  class Diary(Home):
    kept: list = []

    def parked_on(self, name, seconds):
      self.kept.append((name, seconds))

    def came_along(self, name):
      self.kept.append((name, "along"))
  clock, diary, messages = [0.0], Diary(), Messages(started=False)
  parked = Parked(sm=messages, wifi=lambda: "net", clock=lambda: clock[0], home=diary)
  for _ in range(4):
    assert parked()
    clock[0] += 20.0
  messages["deviceState"].started, messages["carState"].vEgo = True, 20.0
  for _ in range(5):
    clock[0] += 20.0
    assert not parked()
  assert diary.kept[:4] == [("net", 0.0), ("net", 20.0), ("net", 20.0), ("net", 20.0)] and set(diary.kept[4:]) == {("net", "along")}


def test_a_silent_comma_is_not_parked():
  messages = Messages(brake=True)
  messages.alive = {"deviceState": False, "carState": False}
  assert not after(messages)


# The page and its files

@pytest.fixture
def disk(tmp_path, monkeypatch):
  monkeypatch.setenv("LOG_ROOT", str(tmp_path / "realdata"))
  monkeypatch.setenv("DRIVE_SERVER_DIR", str(tmp_path / "server"))
  monkeypatch.setattr(server.shutil, "disk_usage", lambda _path: SimpleNamespace(free=60, total=100))
  for route, count in ((OLD, 1), (NEW, 3)):
    for number in range(count):
      folder = tmp_path / "realdata" / f"{route}--{number}"
      folder.mkdir(parents=True)
      for name in ("rlog.zst", "qlog.zst", "fcamera.hevc", "dcamera.hevc"):
        (folder / name).write_bytes(f"{route} {number} {name}".encode() * 50)
      (folder / "qlog.zst").write_bytes(zstandard.ZstdCompressor().compress(b"".join(
        messaging.new_message("carState", logMonoTime=number * 100 + step).to_bytes() for step in range(30))))
  (tmp_path / "realdata" / "clips").mkdir()
  live = places.live(NEW)
  live.parent.mkdir(parents=True)
  live.write_text('{"t":1}\n')
  return tmp_path


class FakeMaker:
  def __init__(self, is_parked=True):
    self.is_parked, self.why, self.working, self.asked = is_parked, "The car is off", None, []
    self.may_download = is_parked

  def waiting(self):
    return self.asked

  def ask(self, route):
    self.asked.append(route)


class Done:
  """A process that did its work when it was started."""
  pid, returncode = 0, 0

  def __init__(self, route, jobs):
    self.jobs = jobs
    small.make(drives.find(route), 1)

  def poll(self):
    return self.returncode


def prepared(ask, route=NEW):
  assert ask(f"/prepare/{route}", "POST", **{"X-Drive-Server": "1"})[0].status == 202
  ask.server.preparer.step()
  return ask(f"/small/{route}")


@pytest.fixture
def ask(disk):
  running = server.Server(FakeMaker(), port=0, allowed=lambda here, host, port: host == f"127.0.0.1:{port}", bind="127.0.0.1",
                          preparer=server.Preparer(lambda: True, start=Done, sleep=lambda _seconds: None))
  threading.Thread(target=running.serve_forever, daemon=True).start()

  def request(path, method="GET", **headers):
    connection = http.client.HTTPConnection("127.0.0.1", running.server_port, timeout=10)
    connection.request(method, path, headers=headers)
    answer = connection.getresponse()
    body = answer.read()
    connection.close()
    return answer, body
  request.server = running
  yield request
  running.shutdown()
  running.server_close()


def test_every_drive_is_listed_newest_first(ask):
  answer, body = ask("/drives")
  listed = json.loads(body)
  assert answer.status == 200 and [drive["route"] for drive in listed["drives"]] == [NEW, OLD]
  assert listed["drives"][0]["minutes"] == 3 and listed["drives"][0]["bytes"]["road"] > 0 and listed["drives"][0]["video"] == {"state": "none"}
  page, body = ask("/")
  assert page.status == 200 and b"<title>PINE Drives</title>" in body and "default-src 'none'" in page.headers["Content-Security-Policy"]


def test_logs_and_everything_come_as_one_file(ask):
  answer, body = ask(f"/logs/{NEW}")
  names = zipfile.ZipFile(io.BytesIO(body)).namelist()
  assert answer.headers["Content-Disposition"].endswith('_logs.zip"') and f"{NEW}/{NEW}--2/rlog.zst" in names and f"{NEW}/3d_view/camera_reports.jsonl" in names
  assert not any("camera.hevc" in name for name in names)
  everything = zipfile.ZipFile(io.BytesIO(ask(f"/all/{NEW}")[1]))
  assert everything.testzip() is None and f"{NEW}/{NEW}--0/fcamera.hevc" in everything.namelist()
  assert not any(OLD in name for name in everything.namelist())


def test_videos_can_be_asked_for_in_pieces(ask):
  folder = places.made(NEW)
  folder.mkdir(parents=True)
  (folder / compare.RESULT).write_bytes(bytes(range(200)))
  answer, body = ask(f"/watch/{NEW}", Range="bytes=10-19")
  assert answer.status == 206 and body == bytes(range(10, 20)) and answer.headers["Content-Range"] == "bytes 10-19/200"
  assert ask(f"/watch/{NEW}", Range="bytes=-5")[1] == bytes(range(195, 200)) and len(ask(f"/watch/{NEW}")[1]) == 200
  assert ask(f"/watch/{NEW}", Range="bytes=500-")[0].status == 416
  assert "attachment" in ask(f"/side_by_side/{NEW}")[0].headers["Content-Disposition"]


@pytest.mark.parametrize("path", ["/file/x/0/rlog.zst", f"/file/{NEW}/0/..%2f..%2fsecret", f"/file/{NEW}/9/rlog.zst",
                                  f"/file/{NEW}/0/../../secret", "/all/../../etc", f"/watch/{OLD}", f"/wide/{NEW}", "/drives/../x"])
def test_nothing_else_can_be_read(ask, disk, path):
  (disk / "secret").write_text("no")
  assert ask(path)[0].status == 404


def test_only_a_page_opened_from_the_comma_may_ask(ask):
  assert ask("/drives", Host="evil.example:80")[0].status == 403
  assert ask(f"/make/{NEW}", "POST")[0].status == 403 and not ask.server.maker.asked  # another site cannot send this header
  assert ask(f"/make/{NEW}", "POST", **{"X-Drive-Server": "1"})[0].status == 202 and ask.server.maker.asked == [NEW]


def test_it_is_open_on_networks_shared_with_the_phone_and_no_others(monkeypatch, tmp_path):
  from openpilot.starpilot.galaxy import mdns
  from openpilot.starpilot.galaxy.hotspot import ADDRESS
  from openpilot.system.ui.lib.wifi_manager import TETHERING_IP_ADDRESS
  from jetlink.transport.tcp import CABLE_ADDRESS
  assert set(reach.HOTSPOTS) == {ADDRESS, TETHERING_IP_ADDRESS, CABLE_ADDRESS} and reach.NAMES == mdns.NAMES
  monkeypatch.setattr(reach, "on_wifi", lambda: ("192.168.1.23",))
  monkeypatch.setattr(settings, "PATH", tmp_path / "pine.json")
  assert not reach.allowed("192.168.1.23", "192.168.1.23:8090", 8090)  # a new comma
  settings.write(drives=True)
  assert reach.allowed("192.168.1.23", "192.168.1.23:8090", 8090) and reach.allowed("192.168.1.23", "galaxy.local:8090", 8090)
  assert reach.allowed(ADDRESS, f"{ADDRESS}:8090", 8090) and reach.allowed(CABLE_ADDRESS, "galaxy-2.local:8090", 8090)
  settings.write(tmp_path / "pine.json", drives=False)  # the driver shares this Wi-Fi with strangers
  assert not reach.allowed("192.168.1.23", "192.168.1.23:8090", 8090) and reach.allowed(ADDRESS, f"{ADDRESS}:8090", 8090)
  settings.write(drives=True)
  assert not reach.allowed("192.168.1.23", "drives.evil.example:8090", 8090)  # a website that points at the comma
  assert not reach.allowed("192.168.1.23", "192.168.1.23:80", 8090) and not reach.allowed("192.168.1.23", "", 8090)
  assert not reach.allowed("10.0.0.7", "10.0.0.7:8090", 8090)  # the car's Android Auto network
  assert not reach.allowed("100.71.2.3", "100.71.2.3:8090", 8090)  # mobile data


def test_only_private_addresses_of_wifi_count(monkeypatch):
  addresses = {"wlan0": "172.20.10.4", "eth0": "8.8.8.8"}
  monkeypatch.setattr(reach, "_address", lambda name: addresses[name])
  assert reach.on_wifi() == ("172.20.10.4",)  # an iPhone's hotspot
  addresses.pop("wlan0")
  monkeypatch.setattr(reach, "_address", lambda name: addresses[name] if name in addresses else (_ for _ in ()).throw(OSError()))
  assert reach.on_wifi() == ()


def test_large_downloads_wait_until_parked(ask):
  ask.server.maker.is_parked = ask.server.maker.may_download = False
  assert ask(f"/all/{NEW}")[0].status == 409 and ask("/drives")[0].status == 200
  assert prepared(ask)[0].status == 200
  ask.server.maker.may_download = True  # it stands still: they may be read, though no video is made
  assert ask(f"/all/{NEW}")[0].status == 200


def test_standing_still_for_a_while_is_enough_to_download():
  clock, messages = [0.0], Messages()
  parked = Parked(sm=messages, wifi=lambda: "", clock=lambda: clock[0], home=Home())
  for seconds, standing in ((0, False), (10, False), (21, True)):
    clock[0] = seconds
    assert not parked() and parked.standing == standing
  messages["carState"].vEgo = 3.0
  assert not parked() and not parked.standing


# Downloads that break off

@pytest.mark.parametrize("path", (f"/logs/{NEW}", f"/all/{NEW}", f"/small/{NEW}"))
def test_a_download_says_its_size_and_continues_where_it_broke_off(ask, path):
  prepared(ask)
  answer, whole = ask(path)
  tag = answer.headers["ETag"]
  assert answer.status == 200 and int(answer.headers["Content-Length"]) == len(whole) and answer.headers["Accept-Ranges"] == "bytes" and tag
  assert "no-store" not in answer.headers["Cache-Control"]
  for begin in (0, 1, 29, 31, 700, len(whole) // 2, len(whole) - 30, len(whole) - 1):
    part, rest = ask(path, Range=f"bytes={begin}-", **{"If-Range": tag})
    assert part.status == 206 and rest == whole[begin:] and part.headers["ETag"] == tag, begin
  assert ask(path, Range="bytes=100-199")[1] == whole[100:200]
  again, body = ask(path, Range="bytes=100-", **{"If-Range": '"something else"'})
  assert again.status == 200 and len(body) == len(whole)  # it changed meanwhile: all of it, from the start
  size, nothing = ask(path, "HEAD")
  assert size.headers["Content-Length"] == str(len(whole)) and nothing == b""


def test_logs_that_go_on_growing_do_not_change_a_download(ask, disk, monkeypatch):
  log = disk / "comma.log"
  log.write_text("one\n")
  monkeypatch.setattr(bundle.drives, "system_logs", lambda _drive: [("system/comma.log", log)])
  first = ask(f"/logs/{NEW}")
  with open(log, "a") as handle:
    handle.write("two\n")
  second = ask(f"/logs/{NEW}")
  assert first[1] == second[1] and first[0].headers["ETag"] == second[0].headers["ETag"]
  assert zipfile.ZipFile(io.BytesIO(first[1])).read(f"{NEW}/system/comma.log") == b"one\n"


def test_the_small_log_says_what_is_missing(ask, disk):
  folder = disk / "realdata" / f"{NEW}--1"
  (folder / "qlog.zst").write_bytes(b"x" * 3000)
  log = zipfile.ZipFile(io.BytesIO(prepared(ask)[1]))
  names = log.namelist()
  assert f"{NEW}/{NEW}--2/qlog.zst" in names and f"{NEW}/3d_view/camera_reports.jsonl" in names and f"{NEW}/trouble_report.txt" in names
  assert f"{NEW}/{NEW}--1/qlog.zst" not in names and not any("camera.hevc" in name or "rlog" in name for name in names)
  about = json.loads(log.read(f"{NEW}/about.json"))
  assert f"{NEW}--1/qlog.zst" in about["left_out"] and about["minutes"] == 3 and "jetlink" in about and about["detail"]["full"] == [0, 2]
  text = json.dumps(about).lower()
  assert "mapbox" not in text and "token" not in text and "password" not in text


def test_a_phone_never_waits_for_a_small_log_without_an_answer(ask):
  def state():
    return next(drive["small"] for drive in json.loads(ask("/drives")[1])["drives"] if drive["route"] == NEW)
  assert state() == {"state": "none"}
  answer, page = ask(f"/small/{NEW}")  # the link itself, such as from a bookmark
  assert answer.status == 202 and b'http-equiv="refresh"' in page and state() == {"state": "working"}
  small.say(NEW, state="working", done=3, of=9)
  assert state() == {"state": "working", "done": 3, "of": 9} and b"3 of 9" in ask(f"/small/{NEW}")[1]
  ask.server.preparer.step()
  answer, body = ask(f"/small/{NEW}")
  assert answer.status == 200 and "small_log.zip" in answer.headers["Content-Disposition"] and state() == {"state": "done", "bytes": len(body)}


def test_a_small_log_that_failed_says_why_and_can_be_tried_again(ask, monkeypatch):
  class Killed(Done):
    returncode = -9

    def __init__(self, _route, jobs):
      tried.append(jobs)
  tried: list = []
  preparer = ask.server.preparer
  good, preparer._start = preparer._start, Killed
  assert prepared(ask)[0].status == 202
  assert tried == [server.TOGETHER, 1]  # once more with less memory
  assert "memory" in preparer.state(drives.find(NEW))["why"]
  preparer._start = good
  assert prepared(ask)[0].status == 200


def test_driving_off_and_parking_do_not_lose_what_a_small_log_has(disk):
  parked, started = [True, True, False, False, True], []

  class Long:
    pid = 0

    def __init__(self, _route, jobs):
      started.append(jobs)
      self.returncode, self.left = None, 3 if len(started) == 3 else 99

    def poll(self):
      self.left -= 1
      self.returncode = 0 if self.left <= 0 else self.returncode
      return self.returncode
  preparer = server.Preparer(lambda: parked.pop(0) if len(parked) > 1 else parked[0], start=Long, sleep=lambda _seconds: None)
  ended = []
  preparer._end = lambda process: ended.append(process) if process.returncode is None else None
  preparer.ask(NEW)
  preparer.step()
  assert started == [server.TOGETHER, 1, server.TOGETHER] and len(ended) == 2 and preparer.working is None


def test_finished_minutes_are_not_cleaned_again(disk, monkeypatch):
  drive, real, cleaned_now = drives.find(NEW), small.minute, []

  def minute(work):
    if len(cleaned_now) == 2:
      raise RuntimeError("driven off")
    cleaned_now.append(work)
    real(work)
  monkeypatch.setattr(small, "minute", minute)
  with pytest.raises(RuntimeError):
    small.make(drive)
  monkeypatch.setattr(small, "minute", lambda work: (cleaned_now.append(work), real(work)))
  assert not small.ready(drive)
  small.make(drive)
  assert len(cleaned_now) == 3 and small.ready(drive) and not (places.small(NEW) / small.MINUTES).exists()
  (disk / "realdata" / f"{NEW}--3").mkdir()
  (disk / "realdata" / f"{NEW}--3" / "qlog.zst").write_bytes((disk / "realdata" / f"{NEW}--2" / "qlog.zst").read_bytes())
  os.utime(disk / "realdata" / f"{NEW}--3" / "qlog.zst", (2e9, 2e9))
  assert not small.ready(drives.find(NEW))


def test_several_at_a_time_make_the_same(disk):
  one = zipfile.ZipFile(small.make(drives.find(NEW), 1))
  first = {name: one.read(name) for name in one.namelist() if "about" not in name and "trouble" not in name}
  several = zipfile.ZipFile(small.make(drives.find(NEW), 3))
  assert first and first == {name: several.read(name) for name in first}


def _ended(_work):
  os.kill(os.getpid(), signal.SIGKILL)


def test_one_that_is_ended_from_outside_is_not_waited_for():
  with pytest.raises(BrokenProcessPool):
    list(small._each(_ended, [1, 2, 3, 4], 2))


def test_every_minute_of_a_long_drive_is_in_it_and_the_worst_in_full():
  minutes = {number: {"full": 1000, "thin": 250, "bare": 50, "worth": 4.0 if number == 7 else 1.5 if number in (20, 30) else 0.0} for number in range(200)}
  chosen, lost = small.choose(minutes, 14_000)
  assert not lost and set(chosen) == set(minutes) and chosen[7] == "full" and chosen[20] == chosen[30] == "full"
  assert sum(minutes[number][level] for number, level in chosen.items()) <= 14_000
  assert set(small.choose(minutes, 1e9)[0].values()) == {"full"}
  chosen, lost = small.choose(minutes, 5_000)
  assert len(lost) == 100 and 7 in chosen and max(lost) < min(set(chosen) - {7, 20, 30})  # the newest stay


def test_less_detail_keeps_every_event_and_thins_what_comes_all_the_time():
  messages = [("carState", step * 10**8, b"c") for step in range(600)] + [("onroadEvents", step, b"e") for step in range(50)]
  less = small._less(messages, small.BARE)
  assert less.count(b"e") == 50 and 100 <= less.count(b"c") <= 150
  assert small._less(messages, {}) == b"c" * 600 + b"e" * 50


def test_of_many_system_logs_only_warnings_are_kept_and_of_long_reports_every_so_many(tmp_path, monkeypatch):
  log = tmp_path / "swaglog.1"
  log.write_text('{"msg": "a", "levelnum": 20}\n{"msg": "b", "levelnum": 40}\nplain\n')
  assert small._lines(log, True) == log.read_bytes()
  assert small._lines(log, False) == b'{"msg": "b", "levelnum": 40}\nplain\n'
  reports = tmp_path / "camera_reports.jsonl"
  reports.write_text("".join(f'{{"t":{number}}}\n' for number in range(1000, 2000)))
  monkeypatch.setattr(small, "TEXT_MOST", 3000)
  assert [json.loads(line)["t"] for line in small._lines(reports, False).splitlines()] == list(range(1000, 2000, 4))


def test_a_lock_that_a_power_cut_left_does_not_keep_a_drive_recording(disk):
  folder = disk / "realdata" / f"{NEW}--2"
  (folder / "rlog.lock").touch()
  assert drives.find(NEW).recording
  for path in folder.iterdir():
    os.utime(path, (1.7e9, 1.7e9))
  assert not drives.find(NEW).recording


def test_a_wrong_clock_at_the_start_neither_dates_a_drive_nor_brings_the_logs_of_months(tmp_path, monkeypatch):
  from openpilot.common.hardware.hw import Paths
  from openpilot.starpilot.system.starport import identity
  records, logs = tmp_path / "realdata", tmp_path / "swaglog"
  monkeypatch.setattr(places, "recordings", lambda: records)
  monkeypatch.setattr(Paths, "swaglog_root", staticmethod(lambda: str(logs)))
  monkeypatch.setattr(identity, "LOG_DIR", tmp_path / "none")
  logs.mkdir()
  begin, wrong = 1_750_000_000.0, 1_740_000_000.0
  for number in range(6):
    folder = records / f"{NEW}--{number}"
    folder.mkdir(parents=True)
    (folder / "qlog.zst").write_bytes(b"x")
    os.utime(folder / "qlog.zst", (wrong if number == 0 else begin + 60 * (number + 1),) * 2)
  for number, at in enumerate((begin - 9e6, begin - 4e6, begin - 2000, wrong, wrong + 30, begin + 100, begin + 300, begin + 360 + 2000)):
    (logs / f"swaglog.{number:010}").write_text("x")
    os.utime(logs / f"swaglog.{number:010}", (at, at))
  drive = drives.find(NEW)
  assert drive.span() == (begin, begin + 360) and drives.describe(drive)["started"] == begin
  assert [name for name, _ in drives.system_logs(drive) if name.startswith("system/")] == [f"system/swaglog.{number:010}" for number in (3, 4, 5, 6)]


def test_the_trouble_report_needs_no_parked_car_and_names_nobody(ask, monkeypatch, tmp_path):
  from openpilot.starpilot import trouble
  monkeypatch.setattr(trouble, "starpilot_storage_root", lambda: tmp_path)
  trouble.write(trouble.entry("Lane Keep Is Off", why=["Big Model Loading"], place="latitude: 47.123456, longitude: 8.123456"))
  trouble.write(trouble.entry("Screen went off", code=-9))
  text = ask("/trouble")[1].decode()
  assert text.index("Screen went off") < text.index("Big Model Loading")  # the newest first
  assert "47.123456" not in text


def test_an_archive_is_a_plain_zip_whatever_its_size(tmp_path):
  items = []
  for number in range(5):
    path = tmp_path / f"{number}.bin"
    path.write_bytes(bytes([number]) * (number * 1000))
    items.append(Item.of(f"folder/caf\u00e9 {number}.bin", path))
  archive = Archive(items)
  whole = b"".join(archive.read())
  assert len(whole) == archive.size
  opened = zipfile.ZipFile(io.BytesIO(whole))
  assert opened.testzip() is None and opened.read("folder/caf\u00e9 4.bin") == b"\4" * 4000
  items[3].path.unlink()  # deleted to make room while it is sent: the rest stays right
  assert len(b"".join(Archive(items).read())) == archive.size


def test_an_archive_beyond_four_gigabytes(tmp_path, monkeypatch):
  """Its files are holes: nothing that large is written."""
  from openpilot.starpilot.drive_server import packed
  items = []
  for number in range(3):
    path = tmp_path / f"{number}.hevc"
    with open(path, "wb") as handle:
      handle.truncate(2_000_000_000)
    items.append(Item.of(path.name, path))
  (tmp_path / "last").write_bytes(b"here")
  items.append(Item.of("last", tmp_path / "last"))
  monkeypatch.setattr(packed, "checksum", lambda item: packed.zlib.crc32(b"here") if item.name == "last" else 0)
  archive = Archive(items)
  assert archive.size > 6_000_000_000

  class Sent(io.RawIOBase):
    """The archive as a file, read through the same door as a phone continuing a download."""
    at = 0

    def seekable(self):
      return True

    def readable(self):
      return True

    def tell(self):
      return self.at

    def seek(self, offset, whence=0):
      self.at = {0: 0, 1: self.at, 2: archive.size}[whence] + offset
      return self.at

    def readinto(self, buffer):
      data = next((piece for piece in archive.read(self.at) if piece), b"")[:len(buffer)] if self.at < archive.size else b""
      buffer[:len(data)] = data
      self.at += len(data)
      return len(data)
  opened = zipfile.ZipFile(Sent())
  assert opened.namelist() == ["0.hevc", "1.hevc", "2.hevc", "last"] and opened.read("last") == b"here"


def test_what_a_program_writes_can_be_continued():
  same = Same("tag", lambda: iter((b"abc", b"defg", b"h")))
  assert same.measure() == 8
  assert [b"".join(same.read(begin)) for begin in (0, 2, 3, 5, 7)] == [b"abcdefgh", b"cdefgh", b"defgh", b"fgh", b"h"]
  assert not list(same.read(8))


def test_the_video_waits_while_something_is_downloaded(disk):
  process = Process(20)
  made, started, clock = maker(process, lambda now: True)
  made.busy = lambda: 5 <= clock[0] < 200  # longer than driving off would be waited for
  made.step()
  assert started == [NEW] and process.signals == [signal.SIGSTOP, signal.SIGCONT] and process.returncode == 0


# Making videos

class Process:
  pid = 0

  def __init__(self, seconds):
    self.left, self.returncode, self.signals = seconds, None, []

  def poll(self):
    if self.returncode is None and signal.SIGKILL in self.signals:
      self.returncode = -9
    if self.returncode is None and self.left <= 0:
      self.returncode = 0
    return self.returncode

  def wait(self):
    return self.poll()


def maker(process, parked):
  clock, state = [0.0], SimpleNamespace(why="", at=parked)

  def is_parked():
    return state.at(clock[0])
  is_parked.why = "x"

  def sleep(seconds):
    clock[0] += seconds
    if process.signals[-1:] != [signal.SIGSTOP]:
      process.left -= seconds
  made, started = server.Maker(is_parked, start=lambda route: started.append(route) or process, clock=lambda: clock[0], sleep=sleep), []
  made._signal = lambda item, number: item.signals.append(number)
  return made, started, clock


def test_the_newest_drive_is_made_while_parked_and_paused_when_not(disk):
  process = Process(20)
  made, started, _ = maker(process, lambda now: not 5 <= now < 15)
  made.step()
  assert started == [NEW] and process.signals == [signal.SIGSTOP, signal.SIGCONT] and process.returncode == 0 and made.working is None


def test_driving_off_stops_it_and_it_is_tried_again_later(disk):
  process = Process(1000)
  made, started, clock = maker(process, lambda now: now < 5)
  made.step()
  assert process.signals == [signal.SIGSTOP, signal.SIGKILL] and clock[0] < 5 + server.GIVE_UP + 5
  assert made._next() == NEW


def test_nothing_is_made_while_driving_or_of_the_drive_being_recorded(disk):
  made, started, _ = maker(Process(1), lambda now: False)
  made.step()
  assert not started
  (disk / "realdata" / f"{NEW}--2" / "rlog.lock").touch()
  made, started, _ = maker(Process(1), lambda now: True)
  made.step()
  assert started == [OLD]


def test_a_video_that_failed_is_only_tried_again_when_asked(disk):
  process = Process(1)
  process.returncode = 1
  made, started, _ = maker(process, lambda now: True)
  for _ in range(4):
    made.step()
  assert started == [NEW, OLD]
  made.ask(OLD)
  made.step()
  assert started == [NEW, OLD, OLD]


def test_old_videos_make_room_and_reports_of_deleted_drives_go(disk, monkeypatch):
  free = [5]
  monkeypatch.setattr(server.shutil, "disk_usage", lambda _path: SimpleNamespace(free=free[0], total=100))
  for route in (OLD, NEW):
    places.made(route).mkdir(parents=True)
  places.live("0000000a--ab12cd34ef").touch()
  assert not server.Maker.make_room()
  assert not places.made(OLD).exists() and places.made(NEW).exists() and not places.live("0000000a--ab12cd34ef").exists() and places.live(NEW).exists()
  assert (disk / "realdata" / f"{OLD}--0" / "fcamera.hevc").exists()
  free[0] = 50
  assert server.Maker.make_room()


# Playing a drive back

def test_reports_are_given_back_when_they_arrived(disk):
  path = places.live(NEW)
  lines = [{"t": int(t * 1e9), "view": view, "turn": 0, "report": {"age": 0.2, "lines": [], "things": []}} for t, view in ((10.0, 0), (10.5, 2), (20.0, 2))]
  path.write_text("\n".join(json.dumps(line) for line in lines) + '\n{"t": 21')
  live = compare.LiveReports(path)
  assert live.read(9.9) is None
  report = live.read(10.6)
  assert report["at"] == pytest.approx(10.3) and live.view == 2 and live.read(10.7) is None
  assert live.read(30.0) is None  # too old to have been shown
  assert compare.LiveReports(path).covers(int(9e9), int(21e9)) == pytest.approx(2 / 12)
  assert compare.LiveReports(disk / "missing").covers(0, int(1e9)) == 0


def test_the_view_keeps_its_reports_for_the_drive(disk, monkeypatch):
  from openpilot.starpilot.pine.record import Recorder
  recorder = Recorder(route=lambda: OLD, clock=lambda: 123)
  recorder.keep({"age": 0.1, "lines": [], "things": []}, 1, 0.5)
  recorder.close()
  recorder.keep({}, 0, 0.0)
  assert json.loads(places.live(OLD).read_text()) == {"t": 123, "view": 1, "turn": 0.5, "report": {"age": 0.1, "lines": [], "things": []}}
  Recorder(route=lambda: "../../x").keep({}, 0, 0.0)
  assert sorted(path.name for path in places.live(OLD).parent.iterdir()) == [f"{OLD}.jsonl", f"{NEW}.jsonl"]


def test_the_manager_runs_it_on_and_off_the_road():
  from openpilot.system.manager.process_config import managed_processes
  process = managed_processes["drive_server"]
  assert process.module == "openpilot.starpilot.drive_server.server" and process.should_run(True, None, None) and process.should_run(False, None, None)


def test_the_newest_small_log_is_prepared_before_it_is_asked_for(disk):
  maker = server.Maker(SimpleNamespace(why=""))
  running = server.Server(maker, port=0, bind="127.0.0.1", preparer=server.Preparer(lambda: True, start=Done, sleep=lambda _seconds: None))
  try:
    maker._make_ready()
    assert running.preparer._wanted == [NEW]
    running.preparer.step()
    assert small.ready(drives.find(NEW)) and not small.result(OLD).exists()
    server.Maker._make_ready(SimpleNamespace(_told=None, prepare=maker.prepare))  # after a restart: it is still there
    assert not running.preparer._wanted
    running.preparer.working = NEW
    assert maker.busy()  # videos wait for it
  finally:
    running.server_close()
