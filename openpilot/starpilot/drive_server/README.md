# PINE Drives

A page with every recorded drive: watch it with the 3D view next to the real road, or download the full video and every log.

## Use it

1. **Drive.** Everything is recorded by itself. For a comparison of the 3D view as it ran, have it open on the car screen.
2. **Park.** Parked means any of: the car is off, it stands still with the parking brake on, or it stands still and the comma is
   on your home Wi-Fi. The comma learns which network that is after an hour parked on it (`home_wifi.py`). The gear is never asked.
3. **Put the phone and the comma on the same network** and open `http://galaxy.local:8090`. Type the `http://`.

| Network | Address | |
| --- | --- | --- |
| Home Wi-Fi | `http://galaxy.local:8090` | Best. The comma joins it in its Wi-Fi settings |
| The phone's own hotspot | the same, or the comma's address from its Wi-Fi settings, with `:8090` | Works anywhere |
| Jetlink's cable | `http://192.168.60.1:8090` on the iPad or iPhone | Fastest by far, with Jetlink set to iPhone / iPad |
| The comma's hotspot | `http://172.31.254.1:8090` | Slow: the comma's radio also serves the car screen and its own Wi-Fi |

Galaxy's **Routes** page has a button to it, and the page names the comma's addresses on the network it was opened on.
**On Wi-Fi it is closed until you turn on "PINE: Drive Downloads On Wi-Fi"** in the comma's settings (Device, System, Display),
because then anybody on the same network can open it. Leave it off on a network you share with strangers: the comma's hotspot and
Jetlink's cable work without it. A comma that ran PINE before this switch existed keeps it on.
The page never answers on mobile data, the internet or the car's own network.

| Button | What it is |
| --- | --- |
| Trouble report | At the top of the page: each time lane keep or cruise was refused or the comma's screen went dark, with what was known at that moment. Cleaned like the small log, and also in it |
| Small log | The most telling of the whole drive in at most 24 MB, cleaned so that it can be posted in public. Tap it once to prepare it, a few minutes for a drive of hours; the button says how far it is, and the download starts by itself. Works while driving too, only slower |
| Side by side | Road camera on the left, 3D view on the right, one video |
| Road, Wide, Cabin video | The full recording in original quality, all minutes joined |
| All logs | Every rlog and qlog of the drive, the comma's system, Jetlink and Android Auto logs, and what the 3D view saw |
| Everything | All of the above in one zip. An hour can be many gigabytes |
| Single files | Each minute's files, for sending just one |

Only the small log is cleaned (`cleaned.py`): location, street names, the comma's and the car's serial numbers, network names,
e-mail addresses, keys and most settings are taken out, and kinds of messages nobody has checked are left out. Still look at a log
before posting it. Every other download shows where you drove and who was in the car.

## How it works

- The openpilot logger saves every drive from start to finish, and deletes the oldest when the disk is full. This only reads those files.
- A download has its size from the start and can be continued where it broke off (`packed.py`): archives are laid out from the files'
  sizes, a joined video comes out the same every time, and logs that still grow are held still for half an hour (`bundle.py`).
- The 3D view is not filmed while driving. `record.py` keeps what its camera reader reported, and `compare.py` draws the view again
  from that and the log, with the same code. If the view was not open, the reader is run on the recorded video.
- Videos of the three newest drives are made without asking, others with a button. Work pauses at once when the car is no longer
  parked or something is downloaded, and finished minutes are kept. Videos, never recordings, are deleted when less than 15% of the
  disk is free.
- Large downloads wait until the car is parked or has stood still for 20 seconds.
- The small log is made by a process of its own (`small.py`), minute by minute; what is finished is kept when the car drives off or
  the comma restarts. Every minute of a long drive is in it at least once a second, and those in which something went wrong in more detail;
  `about.json` in it says which. The newest drive's is prepared as soon as the car is parked.
