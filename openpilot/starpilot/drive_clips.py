"""Clips saved from the steering wheel: the last minutes before a press and the minute after it.

The press only leaves a small note beside athenad's clips. After the drive athenad's clip worker turns each note into an
ordinary clip request, so the encoder never competes with driving and the clip shows up wherever clips are listed.
"""
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

SEGMENT_SECONDS = 60
CAMERA_FPS = 20
CAMERA = 'fcamera.hevc'
BEFORE_SECONDS = 180
AFTER_SECONDS = 60
MIN_SECONDS = 5
BITRATE_MBPS = 4
MAX_PENDING = 32
ROUTE = re.compile(r'[a-f0-9]{8}--[a-f0-9]{10}\Z')


@dataclass(frozen=True)
class Note:
  route: str
  position: float  # seconds into the route
  pressed_at: float  # wall clock


def clip_folder(log_root) -> str:
  """athenad keeps each cloud provider's clips apart."""
  from openpilot.starpilot.connect.provider import active_provider
  name = active_provider().name
  return os.path.join(log_root, 'clips' if name == 'comma' else f'clips-{name}')


def segments(log_root, route) -> list[int]:
  found = []
  with os.scandir(log_root) as entries:
    for entry in entries:
      name, _, number = entry.name.rpartition('--')
      if name == route and number.isdigit() and entry.is_dir(follow_symlinks=False):
        found.append(int(number))
  return sorted(found)


def note_press(log_root, clip_path, route: str, *, now: float | None = None) -> bool:
  """Called while driving, so it only looks at directory names and writes one short file."""
  if not ROUTE.match(route or ''):
    return False
  now = time.time() if now is None else now  # noqa: TID251
  numbers = segments(log_root, route)
  if not numbers:
    return False
  current = Path(log_root) / f'{route}--{numbers[-1]}'
  # The camera file is created as its segment opens; its writes never touch the directory's mtime.
  offset = min(max(now - current.stat().st_mtime, 0.), float(SEGMENT_SECONDS))
  folder = Path(clip_path) / '.pending'
  folder.mkdir(parents=True, exist_ok=True)
  if len(os.listdir(folder)) >= MAX_PENDING:
    return False
  note = Note(route, numbers[-1] * SEGMENT_SECONDS + offset, now)
  name = f'{int(now * 1000)}.json'
  temporary = folder / f'.{name}'
  temporary.write_text(json.dumps(asdict(note)))
  os.replace(temporary, folder / name)
  return True


def video_seconds(path) -> float:
  """Frames actually recorded. The drive's last segment is usually shorter than a minute."""
  try:
    probe = subprocess.run(['ffprobe', '-v', 'error', '-count_packets', '-select_streams', 'v:0', '-show_entries',
                            'stream=nb_read_packets', '-of', 'csv=p=0', str(path)], capture_output=True, text=True, timeout=30)
    return min(int(probe.stdout.strip().strip(',')) / CAMERA_FPS, float(SEGMENT_SECONDS))
  except (OSError, ValueError, subprocess.SubprocessError):
    info, folder = os.stat(path), os.stat(os.path.dirname(path))
    return min(max(info.st_mtime - folder.st_mtime - 2., 0.), float(SEGMENT_SECONDS))


def clip_range(log_root, note: Note, *, seconds=video_seconds) -> tuple[float, float] | None:
  """The part of the wanted range that was recorded without a gap around the press."""
  wanted = max(note.position - BEFORE_SECONDS, 0.), note.position + AFTER_SECONDS
  available = {n for n in segments(log_root, note.route) if (Path(log_root) / f'{note.route}--{n}' / CAMERA).is_file()}
  pressed = int(note.position // SEGMENT_SECONDS)
  if pressed not in available and pressed - 1 in available:  # pressed as the segment changed
    pressed -= 1
  if pressed not in available:
    return None
  first = last = pressed
  while first - 1 in available and first * SEGMENT_SECONDS > wanted[0]:
    first -= 1
  while last + 1 in available and (last + 1) * SEGMENT_SECONDS < wanted[1]:
    last += 1
  recorded = last * SEGMENT_SECONDS + seconds(Path(log_root) / f'{note.route}--{last}' / CAMERA)
  start, end = max(wanted[0], first * SEGMENT_SECONDS), min(wanted[1], recorded)
  # Whole frames, and never past the recording.
  start, end = math.ceil(start * CAMERA_FPS) / CAMERA_FPS, math.floor(end * CAMERA_FPS) / CAMERA_FPS
  return (start, end) if end - start >= MIN_SECONDS else None


def still_recording(log_root, route) -> bool:
  return any(name.endswith('.lock') for number in segments(log_root, route)
             for name in os.listdir(Path(log_root) / f'{route}--{number}'))


def take_pending(log_root, clip_path):
  """Yield (note, start, end, filename) for every note ready to become a clip. Each note is used once."""
  folder = Path(clip_path) / '.pending'
  if not folder.is_dir():
    return
  for path in sorted(folder.glob('*.json')):
    try:
      note = Note(**json.loads(path.read_text()))
      if not ROUTE.match(note.route) or not math.isfinite(note.position) or note.position < 0:
        raise ValueError('Invalid clip note')
      if still_recording(log_root, note.route):
        continue
      selected = clip_range(log_root, note)
    except (OSError, TypeError, ValueError):
      selected = None
    if selected is not None:
      yield note, *selected, time.strftime('drive-clip-%Y-%m-%d--%H-%M-%S.mp4', time.localtime(note.pressed_at))
    path.unlink(missing_ok=True)
