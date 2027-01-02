"""What a cleaned log must never contain, whoever posts it wherever. All values here are made up."""

import json

import pytest

from openpilot.cereal import log as schema, messaging
from openpilot.starpilot.drive_server import cleaned
from openpilot.starpilot.drive_server.home_wifi import ENOUGH, HomeWifi

DONGLE, SERIAL, VIN, WIFI, MAIL = "0123456789abcdef", "a1b2c3d4", "1HGCM82633A004352", "Maple House 5G", "driver@example.org"  # privacy: made up
OWN = (DONGLE, SERIAL, WIFI, MAIL)
TOKEN = "pk.eyJ1IjoiZXhhbXBsZSJ9.c2lnbmF0dXJl"


@pytest.mark.parametrize(
  "line, lost",
  [
    (f"registered as {DONGLE}", DONGLE),
    (f'"dongle_id": "{DONGLE}"', DONGLE),
    (f"/data/x/{DONGLE}|0000001a--0123456789", DONGLE),
    (f"joined {WIFI} at -40 dBm", WIFI),
    ("SSID=Corner Cafe, ok", "Corner"),
    (r'{"msg": "{\"ssid\": \"Corner Cafe\", \"n\": 1}"}', "Cafe"),
    ("my-wifi_password_old: password=hunter22", "hunter"),
    ('ssid: "Corner Cafe"', "Corner"),
    (f"mail to {MAIL}", MAIL),
    (f"GET /v4?access_token={TOKEN}&x=1", "eyJ"),
    (f"key {TOKEN}", "eyJ"),
    ("Authorization: Bearer abcdef0123456789", "abcdef0123456789"),
    ("password = 'hunter 22'", "hunter"),
    ("wlan0 aa:bb:cc:dd:ee:0f up", "aa:bb"),
    ("peer 203.0.113.77:443", "203.0"),
    ("got 192.168.1.23/24", "192.168.1"),
    ("fix at 36.11471, -115.17282", "36.11"),
    ('{"latitude": 36.1147, "longitude": -115.1728}', "36.11"),
    ("lat=36.1147 lon=-115.1728", "115.17"),
    ("Dec 24 comma-a1b2c3d4 kernel: up", "a1b2c3d4"),
    ("androidboot.serialno=a1b2c3d4", "a1b2c3d4"),
    ("center: [36.1147, -115.1728]", "115.17"),
    (f"car {VIN} found", VIN),
    ("fe80::1ff:fe23:4567:890a", "4567"),
    ("2001:db8:85a3:0:0:8a2e:370:7334", "8a2e"),
    ("-----BEGIN PRIVATE KEY-----\nMIIabc\n-----END PRIVATE KEY-----", "MIIabc"),
    ("token gho_0123456789abcdefghij", "gho_"),
  ],
)
def test_text_loses_what_is_private(line, lost):
  assert lost in line and lost not in cleaned.text(line, OWN)


@pytest.mark.parametrize(
  "line",
  [
    "frame took 12.345 ms",
    '{"factor": 2.0123456789012345}',
    "speed 13.4, 0.125",
    "torque [0.1234, 0.5678, 0.9012]",
    "http://127.0.0.1:8082",
    "commit 9fdc495b6e67f10384",
    "0000001a--0123456789",
    "Jetlink: USB 3 cable, 480 Mbit",
    "192.168.60.1:5599 joined",
    "version 0.10.3",
    "model took 0.0312 s, 0.0291 s before",
  ],
)
def test_text_keeps_what_finds_faults(line):
  assert cleaned.text(line, OWN) == line


@pytest.mark.parametrize(
  "value", [{"dongle_id": DONGLE, "n": 1}, {"latitude": 36.11471, "k": [1]}, {"at": [36.11471, -115.17282], "ok": True}, {"vin": None, "a": 2}]
)
def test_a_json_message_stays_one(value):
  assert list(json.loads(cleaned.text(json.dumps(value), ()))) == list(value)


def drive_log() -> bytes:
  found = []

  def add(kind, fill, size=None):
    event = messaging.new_message(kind, size) if size is not None else messaging.new_message(kind)
    fill(getattr(event, kind))
    found.append(event.to_bytes())

  def init(data):
    data.dongleId, data.gitCommit, data.gitRemote = DONGLE, "c" * 40, "https://github.com/someone/openpilot.git"
    data.kernelArgs = [f"androidboot.serialno={SERIAL}"]
    rows = data.init("params").init("entries", 3)
    for row, (key, value) in zip(rows, (("PairingEmail", MAIL), ("LastGPSPosition", "36.1147"), ("IsMetric", "1")), strict=True):
      row.key, row.value = key, value.encode()

  add("initData", init)
  add("gpsLocation", lambda gps: setattr(gps, "latitude", 36.1147))
  add("carParams", lambda car: (setattr(car, "carVin", VIN), setattr(car, "carFingerprint", "HONDA_CIVIC")))
  add("carState", lambda car: setattr(car, "vEgo", 12.5))
  add("thumbnail", lambda picture: setattr(picture, "thumbnail", b"JPEG"))
  add("deviceState", lambda device: (setattr(device.networkInfo, "operator", "Telco"), setattr(device, "started", True)))
  event = schema.Event.new_message(logMonoTime=5, valid=True)
  event.logMessage = json.dumps({"msg": "connected", "ssid": WIFI, "ctx": {"dongle_id": DONGLE}})
  found.append(event.to_bytes())
  return b"".join(found)


def test_a_drives_log_keeps_the_driving_and_loses_the_driver():
  result = cleaned.log(drive_log(), OWN)
  events = list(schema.Event.read_multiple_bytes(result))
  assert [event.which() for event in events] == ["initData", "carParams", "carState", "deviceState", "logMessage"]
  first, car, state, device, _ = events
  assert first.initData.gitCommit == "c" * 40 and first.initData.dongleId == "" and not len(first.initData.kernelArgs)
  assert [entry.key for entry in first.initData.params.entries] == ["IsMetric"]
  assert car.carParams.carFingerprint == "HONDA_CIVIC" and car.carParams.carVin == "" and state.carState.vEgo == 12.5 and device.deviceState.started
  for private in (DONGLE, SERIAL, VIN, WIFI, MAIL, "Telco", "JPEG", "36.1147"):
    assert private.encode() not in result
  assert list(schema.Event.read_multiple_bytes(cleaned.log(drive_log()[:-7], OWN)))[-1].which() == "deviceState"  # cut short by losing power


def test_programs_keep_what_they_took_and_lose_how_they_were_started():
  event = messaging.new_message("procLog")
  event.procLog.mem.available = 9
  rows = event.procLog.init("procs", 5)
  for row, (name, memory, line) in zip(rows, (
    ("openpilot.selfd", 9e7, ["openpilot.selfdrive.ui.ui"]), ("python3", 9e7, ["python3", "/data/openpilot/tool.py", f"--token={DONGLE}"]),
    ("wpa_supplicant", 9e6, ["wpa_supplicant", "-i", WIFI]), ("sshd", 9e6, [f"sshd: {MAIL}"]), ("kworker/0:1", 0, []),
  ), strict=True):
    row.name, row.memRss, row.cmdline, row.exe, row.cpuUser = name, int(memory), line, f"/home/{MAIL}", 1.0
  result = cleaned.log(event.to_bytes(), OWN)
  kept, = schema.Event.read_multiple_bytes(result)
  assert kept.procLog.mem.available == 9
  assert [(program.name, list(program.cmdline), program.cpuUser) for program in kept.procLog.procs] == [
    ("openpilot.selfd", ["openpilot.selfdrive.ui.ui"], 1.0), ("python3", ["tool.py"], 1.0), ("wpa_supplicant", [], 1.0), ("sshd", [], 1.0)]
  for private in (DONGLE, WIFI, MAIL):
    assert private.encode() not in result


def test_a_log_that_a_power_cut_left_with_a_hole_is_still_read():
  assert cleaned.words("system/swaglog.0000000001", b"\0" * 5000 + b"one\ntwo\n", OWN) == b"one\ntwo\n"
  with pytest.raises(ValueError):
    cleaned.words("other.log", b"\0" * 50 + b"one", OWN)


def test_kind_and_time_come_from_the_bytes_as_from_the_message():
  for kind in ("carState", "modelV2", "initData", "aolAxisState", "gpsLocation"):
    event = messaging.new_message(kind, logMonoTime=987654321)
    builder = schema.Event.new_message(logMonoTime=987654321)  # laid out in several pieces
    builder.init("logMessage", 40_000)
    assert cleaned.kind_and_time(event.to_bytes()) == (kind, 987654321)
    assert cleaned.kind_and_time(builder.to_bytes()) == ("logMessage", 987654321)


def test_files_keep_their_format_and_what_cannot_be_cleaned_is_refused(tmp_path):
  import zstandard

  packed = tmp_path / "qlog.zst"
  raw = drive_log()
  packed.write_bytes(zstandard.ZstdCompressor().compress(raw))
  assert zstandard.ZstdDecompressor().decompressobj().decompress(cleaned.file(packed, OWN)) == cleaned.log(raw, OWN)
  reports = tmp_path / "camera_reports.jsonl"
  reports.write_text(json.dumps({"t": 1, "report": {"map": {"roads": [{"name": "Maple Street", "w": 7.2}]}}}) + "\n{broken")
  assert json.loads(cleaned.file(reports, OWN)) == {"t": 1, "report": {"map": {"roads": [{"w": 7.2}]}}}
  binary = tmp_path / "core"
  binary.write_bytes(b"\x7fELF\0\0")
  with pytest.raises(ValueError):
    cleaned.file(binary, OWN)


def test_home_is_where_the_comma_is_parked_and_a_hotspot_never_is(tmp_path):
  home = HomeWifi(tmp_path / "home.json")
  home.parked_on("House", ENOUGH - 1)
  assert not home.is_home("House")
  home.parked_on("House", 2)
  home.parked_on("Cafe", ENOUGH / 4)
  home.parked_on("My phone", 3 * ENOUGH)
  assert home.is_home("My phone")
  home.came_along("My phone")
  home.came_along("My phone")
  assert home.is_home("House") and not home.is_home("Cafe") and not home.is_home("My phone") and not home.is_home("")
  again = HomeWifi(tmp_path / "home.json")
  assert again.is_home("House") and not again.is_home("My phone") and b"House" not in (tmp_path / "home.json").read_bytes()
