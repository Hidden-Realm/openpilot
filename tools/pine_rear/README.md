# A rear camera for PINE

A Windows program that watches the road behind through a USB camera on the trunk, and tells the comma who is there. PINE then draws those cars in the 3D view, follows
them while they pass you, reads the lane paint behind you, and holds back a lane change that would begin by itself while somebody is beside you or comes up fast.

> [!WARNING]
> An experiment. It was tested with calculated roads, recorded videos and an emulated comma on a real Windows, not yet in a car. It only draws and holds back: nothing steers
> or brakes because of it, and it can miss a car. Look yourself, always.

```mermaid
flowchart LR
  K[USB camera] --> L[This program: cars, lane lines, its own aim]
  L -- "Jetlink's USB cable, or Wi-Fi" --> R[comma: receiver]
  R --> V[PINE 3D view]
  R --> H[holds back automatic lane changes]
  R -- "speed, turning, lane lines" --> L
  J[Jetlink on the same laptop] <-- "the same cable" --> C[comma: driving model]
```

## What you need

- A Windows 11 laptop. With two graphics cards the program takes the one in the processor if it is fast enough, and leaves the strong one to Jetlink. With one,
  Jetlink comes first. With none the detector looks a few times a second.
- A wide USB camera with 1920 x 1080 and 30 pictures a second (MJPEG). It is made for InnoMaker's U20CAM with a lens of about 120 degrees.
- This branch on the comma: choose `pine-rear-camera` as the target branch under Settings, Software, or install `installer.comma.ai/Hidden-Realm/pine-rear-camera`.
- For the cable: [Jetlink 0.12.1 for Windows](https://github.com/zoompilot/jetlink/releases/tag/v0.12.1) or none at all; both programs use the cable at the same time.

## Setting it up

1. **Get the program.** Open the newest run of [PINE rear camera](../../../../actions/workflows/pine-rear-camera.yaml) on GitHub, sign in, and download
   *PINE-Rear-Camera-Windows* at the bottom. Unpack it anywhere and start `PINE Rear Camera.exe`. Windows warns about a program it does not know: *More info*, *Run anyway*.
2. **Check the lens**, before the camera is mounted. Press *Check the lens*. The screen shows a chessboard; hold the camera in front of it at different places and
   angles until the bar is full. It takes two minutes, once. Without it distances are off by some percent, more at the sides.
3. **Mount the camera** in the middle of the trunk, level, looking straight back, with the horizon a little above the middle of the picture. A few degrees do not
   matter, they are measured. Keep bumper and trunk lid out of the picture as far as possible. Upside down is fine: say so in *Settings*.
4. **Measure one distance**: from the comma's lenses straight back to the camera's lens, and enter it in *Settings*. Height is found while driving; if you measured it,
   enter it and it stays.
5. **On the comma** turn on *PINE: Rear Camera On A Computer* (Settings, Device, System, Display, or in Galaxy) while parked.
   - **Cable:** set Jetlink to *USB computer* and use its USB 3 cable. No code, no driver.
   - **Wi-Fi:** laptop and comma in the same network. The code stands at the switch; enter it in the program's *Settings*. Wireless Android Auto keeps the comma's Wi-Fi to itself, so with it use the cable.
6. **Drive.** After a minute or two straight ahead above 15 mph the program knows how the camera points, and keeps it up to date.

The line *Rear camera* above PINE's map sign says how it does.

## When something does not work

- **Looking for the comma** with the cable in: is the switch on, Jetlink on *USB computer*, and was the comma parked when you switched it on? The USB device changes only while parked.
  Jetlink on the laptop must see the comma too.
- **No pictures:** another program has the camera, or Windows' privacy settings forbid it to desktop apps.
- **Cars stand in the wrong lane or too far away:** check the lens, press *Forget how the camera points*, drive straight for two minutes.
- **Record** keeps the camera's pictures and what the comma said meanwhile in *Videos\PINE Rear Camera* on the laptop. Drag such a video onto the program to play it
  again; the comma gets nothing of it. Nothing is ever uploaded. Recordings show other people's cars: do not put them into this repository.
- A short log without places or speeds is in `%APPDATA%\PINE Rear Camera\log.txt`.

## How it works

| | |
| --- | --- |
| [`camera.py`](pine_rear/camera.py), [`lens.py`](pine_rear/lens.py) | the newest picture, redrawn as comma's own wide camera would have taken it |
| [`detector.py`](pine_rear/detector.py), [`graphics.py`](pine_rear/graphics.py) | PINE's larger network on a graphics card, last in line behind Jetlink; it rests when the driving model gets slower |
| [`eyes.py`](pine_rear/eyes.py) | PINE's own [`sense`](../../openpilot/starpilot/pine/sense) programs for following cars and reading paint, driven backward |
| [`calibrate.py`](pine_rear/calibrate.py) | where the camera points, how high it is and how it leans, from how the picture moves |
| [`link.py`](pine_rear/link.py), [`usb_link.py`](pine_rear/usb_link.py) | the cable through Windows' own WinUSB, or Wi-Fi |
| [`engine.py`](pine_rear/engine.py), [`window.py`](pine_rear/window.py) | all of it together, and the window |
| [`pine/rear`](../../openpilot/starpilot/pine/rear) | the comma's side: what is said ([`protocol.py`](../../openpilot/starpilot/pine/rear/protocol.py)), who listens, who is in the way of a lane change |

Cars and lines go to the comma, never pictures. That is a few kilobytes a second, and the comma does no vision work for it.

**One cable, two programs.** Jetlink's server keeps its USB interface to itself. So while the rear camera is switched on, the comma shows a second one beside it, made of
the kernel's MTP function and named for WinUSB (`jetlink-root.sh gadget --rear`). Jetlink needs no change. If the comma cannot set that up, it goes
back to Jetlink's interface alone.

## Working on it

```
pip install -r requirements-build.txt
python -m pytest tests -c /dev/null --rootdir=.      # a calculated road through the whole chain, also on Linux
python -m pine_rear [video.mp4] [--no-window]        # from this folder, with the repository's root in PYTHONPATH
pyinstaller --noconfirm build.spec
```

[`windows/test_cable.py`](windows/test_cable.py) tries the cable with an emulated comma beside Jetlink's released server. GitHub runs all of it on every push to this branch.
