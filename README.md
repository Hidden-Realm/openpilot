<h1 align="center">🌲 PINE</h1>
<p align="center"><b>Perception-Integrated Navigation Environment</b><br>
What your comma's cameras see and what the map knows, merged into one live 3D picture of the road.</p>
<p align="center"><b>Public Alpha 1</b> · built on <a href="https://github.com/StarPilotHQ/StarPilot">StarPilot</a> and <a href="https://github.com/commaai/openpilot">openpilot</a></p>

![PINE on a three-lane road: cars in the next lanes, oncoming trucks across the median, green lights over the junction ahead](docs/pine/road.png)

> [!WARNING]
> PINE is an alpha for people who like to test. It draws a picture; **it never steers or brakes**, and the picture can be wrong or late. The driving underneath
> is StarPilot's, a driver assistance system: watch the road and be ready to take over at any time. Driver monitoring stays on.

## Install

On the comma's setup screen choose **Custom Software** and enter:

```
installer.comma.ai/Hidden-Realm/pine
```

Already running another fork? Uninstall it first (**Settings → Software → Uninstall**), then enter the address above. Updates arrive by themselves on Wi-Fi. No account,
no GitHub and no computer needed.

| You need | |
| --- | --- |
| A comma 3, 3X or four | as for StarPilot |
| A [car StarPilot supports](docs/VEHICLE_COMPATIBILITY.md) | PINE adds one: the 6-speed manual 2023-26 Acura Integra. Everything else drives exactly as in StarPilot's testing branch |
| An Android Auto car screen | that is where PINE is drawn, through StarPilot's [StarPort](https://wiki.firestar.link) |
| A free [Mapbox](https://account.mapbox.com) key | only for mapped roads. Enter it in Galaxy's navigation settings. It stays on your comma |

Then open the road view on the car screen and press the **road button** beside the exit button. The second button and your finger turn the view.

If your phone uses the same screen with CarPlay or Android Auto: once you choose the phone there, the comma stays away until you choose it again in the
car's menu, or press *Connect* in Galaxy.

## See it

| | |
| --- | --- |
| ![Waiting at a junction, seen from above and behind](docs/pine/junction.png) **Junctions.** Cross streets, turn lanes, medians and lights come from the map; cars, buses and people from the cameras. | ![Seen from high above](docs/pine/above.png) **Any angle.** Drag to look from above, the side or the front. |
| ![The same road without map data](docs/pine/cameras_only.png) **Cameras alone.** No map, no key, no internet: your own road, its lane paint and the traffic around you. | ![The same road with map data](docs/pine/road.png) **With the map.** The other side of the road, the cross street ahead and real lane counts join in. |
| ![The route turns right at the next junction, a card shows the turn, and a music pill sits at the bottom](docs/pine/route.png) **Your route on the road.** It lies in your lane and leaves it at the turn, with the time and distance left. | ![A full-screen music player with playlists](docs/pine/music.png) **Music.** Tap the pill for the player. Tap *Back to PINE* for the road. |

<sub>These pictures are drawn by PINE's own renderer from a made-up town (<a href="tools/pine/pictures.py">tools/pine/pictures.py</a>), with made-up songs. No recorded drive is in this repository.</sub>

## What it does

- **Sees traffic.** Cars, pickups, vans, trucks, buses, motorcycles, bicycles and people, with the direction they face, in every lane, oncoming too. Drawn vehicles
  keep to their lanes, side streets and driveways. One that was recognized is followed until it is gone, also when only its side is still in the picture. They never overlap, slide sideways or spin on the spot.
- **Sees who is beside you.** The cabin camera looks through the side windows, where no road camera does. A car or truck there is drawn in the next lane, and
  a lane change that would start by itself waits for it. It can miss one: look yourself, always. Nudging the wheel still starts the change.
- **Sees who is behind you**, with a USB camera on the trunk and a Windows laptop, over Jetlink's cable: who comes up, who passes, and the paint behind you.
  An experiment of the `pine-rear-camera` branch. [Set it up](tools/pine_rear/README.md)
- **Sees walls.** Driving slowly it measures what stands around you from how the picture moves, and ends the road there: in a parking garage, a yard or a dead end.
- **Reads paint.** Dashed, solid, double and yellow lines, turn lanes and medians, as they are on the road.
- **Knows the road.** Matches GPS, cameras and map, and shows mapped roads only while they agree. A small sign says which: 🟢 both agree, 🟡 the map does not fit,
  🔴 no map here. Tap it to switch the map off: ⚪ cameras only.
- **Shows the way.** Share a place from Apple Maps, Google Maps or Waze, and its route lies on the road in front of you. [Set it up](#navigation-and-music)
- **Plays along.** A pill with the song, its cover and progress, and a full player behind it, through StarPort's Spotify or your phone's Bluetooth.
- **Shows how hard it steers.** The arc at the top fills to the side the steering pulls to and turns orange near the car's limit.
- **Counts lanes.** Mapbox does not, OpenStreetMap does. PINE matches the two and draws each road as wide as it is.
- **Works offline.** Pick a state under *Speed Limit & Lane Maps* in Galaxy and its roads are kept on the comma. In a new area it fetches what is around you, over
  LTE too, and remembers roads you drive often.
- **Runs on the comma alone.** One spare processor core for the cameras. When driving needs the comma it draws less often and rests its detector, and it comes back by itself. With a [Jetlink](openpilot/starpilot/models/JETLINK.md) or Chestnut
  running the driving model, PINE uses the freed graphics chip for a detector that sees farther.
- **Keeps your drives.** `http://galaxy.local:8090`: every drive as video, all logs, and the 3D view side by side with the real road. It opens on the comma's own
  hotspot; for your home Wi-Fi turn on *Drive Downloads On Wi-Fi*.
  [More](openpilot/starpilot/drive_server/README.md)

## Navigation and music

**Navigation**

1. In Galaxy open **Navigation → Setup** and enter the public token (it starts with `pk.`) of a free [Mapbox](https://account.mapbox.com/access-tokens/) account.
2. Put the [StarPilot app](https://firestar.link/ios) on your phone and connect it to the comma. On an iPhone, open a place in **Apple Maps**, tap **Share**, then
   **StarPilot**. The first time, scroll the row of apps to **More** and turn StarPilot on. Without the app, copy the link and paste it into the search field of
   Galaxy's Navigation page.
3. The comma works out the route itself. PINE shows it as soon as there is a GPS fix.

Apple Maps only hands over the place. The route and its turns come from Mapbox or Google, so they can differ from those on the phone.

**Music**

1. Set up Spotify in Galaxy under **Spotify & Phone Audio**. Then, with your phone and the comma on the same Wi-Fi, open the Spotify app, tap the device icon and pick
   **StarPilot**. That signs the comma in, once. The pill appears by itself. *Up Next* and *Recent* work right away.
2. For all your playlists and liked songs, sign in once under **Playlists on the Car Screen** on the same page, in Galaxy
   in a browser. It leads you through making a free Spotify app of your
   own, as Spotify asks. The sign-in stays on your comma.

## How it works

```mermaid
flowchart LR
  C[Road cameras] --> D[Vehicle detector] --> T[Tracker]
  C --> P[Paint reader]
  M[Mapbox roads] --> R[Map matcher]
  N[Navigation route] --> W
  O[OpenStreetMap lane counts] --> R
  G[GPS] --> R
  P --> R
  T --> W[One steady road]
  P --> W
  R --> W
  L[Driving model: lanes and path] --> W
  W --> S[3D view on the car screen]
```

Everything runs in its own low-priority process and reads what driving publishes. The one thing it says to it is that somebody is beside you. If PINE is slow it draws less often. After an error it starts again, and only
when that does not help the screen stays with the camera and says why.
The code lives in [`openpilot/starpilot/pine`](openpilot/starpilot/pine/__init__.py); the maps in [`openpilot/starpilot/navigation`](openpilot/starpilot/navigation).

All switches are on the comma under **Settings → Device → System → Display**: *PINE 3D Road View*, *Find Traffic & Lane Markings*, *Mapped Roads*, *Larger Detector With Jetlink* and
*Drive Downloads On Wi-Fi*.

## How well it sees

Measured on comma's public example drives and set-aside pictures of comma10k, by day and by night, against a detector some 30 times as large that is far too slow for
the comma. No picture from anybody's car was used, neither here nor to train it.

| | The comma alone |
| --- | --- |
| Vehicles found in one picture of the narrow camera, when 80 % of what it says is right | 73 % (92 % of those near) |
| The same in the wide camera | 59 % |
| Vehicles in the 3D view that are where the large detector has one | 81 % |
| Vehicles in the 3D view with nothing there at all | about 5 % |
| Moments in which a lane line is drawn double | about 1 % |

The rest are real vehicles, drawn some way off. That is what one camera without depth can do; it is a picture for your eyes and never steers or brakes.

The road camera with the wide view is a fisheye, and PINE counts on that: a car next to you is drawn next to you.

## Your privacy

- **PINE sends nothing about you to its makers.** There is no PINE server. StarPilot's crash reports and usage statistics are switched off in this fork.
- Map requests go to Mapbox under your own key, and to the lane map archive; both can tell roughly where you are. Turn off *Mapped Roads* and downloads to stop them.
- Uploads to comma connect or another service you pair work as in StarPilot and are up to you.
- Drives stay on the comma. The drive page is closed on Wi-Fi until you turn on *Drive Downloads On Wi-Fi*; then anyone **on the same Wi-Fi** can open it, so leave it
  off on networks you share with strangers. Galaxy's own dashcam page is StarPilot's and has its own settings.
- Need help? The drive page's **Small log** has location, names, serial numbers and keys taken out. Look through it before you post it, and never post the other files.

**Contributors:** no recordings, logs, coordinates, names, keys or addresses of anybody may enter this repository, also not in tests. Run
`python3 tools/pine/privacy_check.py --install` once in your clone; it stops such commits and pushes, and GitHub checks again.

## Known limits of this alpha

- Lights, signs and vehicles far away, in rain or against low sun are often missed. Do not rely on the picture for anything.
- Lane counts are as good as OpenStreetMap's. Many small streets have none.
- Whole states take hours of parked Wi-Fi and a good part of Mapbox's monthly free tiles. PINE stops at 80 % of them.
- The manual Integra support, its higher steering limit and its dash drawing come from a single car. Treat them as experimental.

Found something? [Open an issue](../../issues) with what you saw, your comma, your car and the small log.

---

# Built on StarPilot

Everything below is StarPilot's. For its features, setup and help see the [StarPilot wiki](https://wiki.firestar.link) and [Discord](https://firestar.link/discord); please
report PINE's problems here and not there.

StarPilot is an open source driver assistance system for comma 3, 3X, and 4. PINE follows its testing branch.

## What's on testing

* **Lane Centering 2.0** can keep the car centered when only one lane line is visible in certain scenarios. When lane markings are unreliable, it falls back to the driving model's path.
* **Enhanced Stops** improves stops at stop signs and traffic lights. Vision Stop Sign Detection uses the road camera to recognize stop signs.
* **Custom Controllers** improve turning behavior on supported vehicles. The Firestar Lateral Method adapts steering to your car, and StarPilot's longitudinal planner manages acceleration and braking on supported radar and vision-only configurations.
* **Custom Models** let you choose from community fine tunes in Galaxy's Model Manager.
* **On-Device UI Replay** lets you review a recorded drive with the driving interface overlaid on the footage.

## StarPort and companion apps

**StarPort** puts the driving display on a compatible Android Auto head unit, with navigation, music controls, and model connection status. Use Mapbox or Google Maps for route guidance, and play audio through compatible car speakers with Spotify Connect or phone audio.

**Galaxy** lets you change settings, download models, update StarPilot, run diagnostics, and manage dashcam footage from your phone. The native apps connect over Wi-Fi, Firestar Link (HTTPS), or Bluetooth. [Download for iOS](https://firestar.link/ios) · [Download for Android](https://firestar.link/android)

## StarPilot's own guides

Find supported hardware, installation steps, and settings in the [StarPilot wiki](https://wiki.firestar.link). Ask questions in the [community Discord](https://firestar.link/discord) or [open a driving support ticket](https://firestar.link/logs).

## More driving and device features

* Always On Lateral keeps steering assistance available independently of adaptive cruise on supported vehicles.
* Speed Limit Controller uses dashboard, map, or vision data. Curve Speed Controller learns from how you take curves.
* Driving Profiles and Traffic Mode, adjustable alert volume, and vehicle-specific tuning.
* Bluetooth keyboards, controllers, and steering wheel remotes.
* Sentry Mode records motion while parked. V-ASM uses the driver-facing camera to detect vehicles alongside the car.

## GM-only Features

* Increased LKAS fault resiliency
* ASCM_INT and SASCM support
* Custom lateral torque controller, with special tuning for Bolts
* 50% extra torque on 2017 Chevy Bolt
* Improved lateral and longitudinal tuning
* Dashboard cruise control display speed spoofing for vehicles with pedal interceptor
* Extra steering wheel button functionality for vehicles with pedal interceptor
* Optional toggle to boot comma when remote starting your vehicle

## Development

Dependencies are included as ordinary source folders. No recursive submodule checkout is needed. [upstream-sync.json](upstream-sync.json) records the openpilot baseline and the source revisions used for vendored dependencies.

The familiar development entry points are retained:

| Command | Purpose |
| --- | --- |
| `./build` | Build the device software using the matching AGNOS environment |
| `./build --panda` | Build the supported Panda firmware targets |
| `./c3` | Open the comma 3 interface on a development host |
| `./c4` | Open the comma four interface on a development host |
| `./onroad` | Open the onroad development view |
| `./dev` | Use the isolated host development environment |
| `./test` | Run local pre-push regression checks without changing device artifacts |

See the [build guide](docs/how-to/laptop-device-build.md) for setup, prerequisites, and target-specific behavior. The [UI guide](openpilot/starpilot/ui/README.md) describes desktop previews and their limits.

## Testing and vehicle support

StarPilot retains upstream vehicle and Panda safety interfaces and adds regression coverage for its custom behavior. The [safety workflow](.github/workflows/safety.yaml) and feature tests cover distinct parts of the system. A passing interface test, model comparison, or bench run does not establish driving support for every configuration.

Support depends on the vehicle configuration and enabled feature. An existing vehicle identifier or settings page does not by itself establish driving support. Model Laboratory currently exposes management controls, but paired driving inference remains unavailable pending integration and Chestnut validation.

## Integrations and credits

StarPilot builds on [comma.ai's openpilot](https://comma.ai/openpilot), which provides automated lane centering, adaptive cruise control, lane change assist, and driver monitoring.

* **JetLink** is an experimental integration with Zeph Leggett / ZoomPilot's host software. Run a larger driving model on a compatible USB-connected laptop, phone, tablet, or Jetson. See the [JetLink setup and hardware guide](openpilot/starpilot/models/JETLINK.md).
* **Chestnut eGPU** is supported on comma 3, 3X, and 4. The 3 and 3X may need additional GPS setup. The model switcher also supports comma's tinygrad driving models.
* Additional vehicle and hardware integrations include the comma pedal interceptor, Toyota SDSU, ZSS and CAN filter configurations, pre-AP Tesla, Ford, and Polestar 2.

Ford-specific lateral-control and vehicle-support work includes substantial adaptations from
[BluePilot](https://github.com/BluePilotDev/bluepilot/tree/bp-7.0), principally developed by
[Alan Polk](https://github.com/alan-polk) with additional BluePilot contributors. StarPilot's
implementation has since diverged, but that does not erase its lineage. See [CREDITS.md](CREDITS.md)
for the code-level provenance and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for applicable
upstream notices and terms. BluePilot and its contributors do not maintain or endorse StarPilot;
please direct support requests for this adaptation to the StarPilot project.

Hyundai, Kia, and Genesis angle steering and related vehicle support include substantial adaptations
from [sunnypilot](https://github.com/sunnypilot/sunnypilot/tree/hkg-angle-steering-2025) and its
[opendbc angle-steering branch](https://github.com/sunnypilot/opendbc/tree/hkg-angle-steering-2025).
StarPilot's implementation has diverged significantly; the upstream contributors do not maintain
this adaptation. Detailed code lineage is recorded in [CREDITS.md](CREDITS.md).

## Third-Party Notices

* Portions of this software include modified versions of the Material Design Icons provided by Google under the Apache License 2.0. A copy of the license is included in the `LICENSE-MDI` file.
* Ford support includes software adapted from BluePilot's `bp-7.0` branch. The source repository contains both a standard MIT notice and a separate custom SUNNYPILOT LLC notice; StarPilot preserves both in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
* Hyundai, Kia, and Genesis support includes software adapted directly from sunnypilot's HKG angle-steering branch and sunnypilot/opendbc. StarPilot preserves the applicable notices in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

> This project uses software from Haibin Wen and SUNNYPILOT LLC and is licensed under a custom license requiring permission for use.
