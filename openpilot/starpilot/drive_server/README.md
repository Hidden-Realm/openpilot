# Drive server

A page on the comma's own hotspot with every recorded drive: watch it with the 3D view next to the real road, or download
the full video and every log.

## Use it

1. **Turn the hotspot on, once.** While parked, open Galaxy → **Galaxy Access & Install → Galaxy Wi-Fi Hotspot**, enable it and
   choose a password of at least 12 characters. It stays on after restarts.
2. **Drive.** Everything is recorded by itself. For a comparison of the 3D view as it ran, have it open on the car screen.
3. **Park.** Parked means any of: the car is off, it stands still with the parking brake on, or it stands still and the comma is
   on the home Wi-Fi network (`HOME_WIFI` in `parked.py`). The gear is never asked.
4. **Join** `TheGalaxy-` followed by the last four characters of the comma's dongle ID with your phone, and stay connected when the phone says it has no internet.
5. **Open** `http://172.31.254.1:8090`. Type the `http://`.

The comma's plain tethering works as well: `http://192.168.43.1:8090`. Its default password is publicly known, so change it first.

| Button | What it is |
| --- | --- |
| Side by side | Road camera on the left, 3D view on the right, one video |
| Road, Wide, Cabin video | The full recording in original quality, all minutes joined |
| All logs | Every rlog and qlog of the drive, the comma's system and Android Auto logs, and what the 3D view saw |
| Everything | All of the above in one zip. An hour can be many gigabytes |
| Single files | Each minute's files, for sending just one |

Logs and videos show where you drove and who was in the car. Share them only with people who may know that.

## How it works

- The openpilot logger saves every drive from start to finish, and deletes the oldest when the disk is full. This only reads those files.
- The 3D view is not filmed while driving. `record.py` keeps what its camera reader reported, and `compare.py` draws the view again
  from that and the log, with the same code. If the view was not open, the reader is run on the recorded video.
- Videos of the three newest drives are made without asking, others with a button. Work pauses at once when the car is no longer
  parked, and finished minutes are kept. Videos, never recordings, are deleted when less than 15% of the disk is free.
- It answers only on the hotspot's addresses, and large downloads wait until the car is parked.
