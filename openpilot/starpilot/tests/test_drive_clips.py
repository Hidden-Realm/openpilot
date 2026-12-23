import json
import os
import shutil
import subprocess

import pytest

from openpilot.starpilot import drive_clips
from openpilot.starpilot.drive_clips import CAMERA, Note, clip_range, note_press, take_pending

ROUTE = '0000000b--ab12cd34ef'


def record(root, numbers, *, camera=True, lock=None):
  for number in numbers:
    folder = root / f'{ROUTE}--{number}'
    folder.mkdir()
    if camera:
      (folder / CAMERA).write_bytes(b'x')
    if number == lock:
      (folder / 'rlog.lock').write_bytes(b'')


def test_press_position(tmp_path):
  record(tmp_path, (0, 1, 10))
  opened = (tmp_path / f'{ROUTE}--10').stat().st_mtime
  assert note_press(tmp_path, tmp_path / 'clips', ROUTE, now=opened + 25)
  note = json.loads(next((tmp_path / 'clips/.pending').glob('*.json')).read_text())
  assert note['route'] == ROUTE and note['position'] == pytest.approx(625)
  assert not note_press(tmp_path, tmp_path / 'clips', '../other', now=opened)
  assert not note_press(tmp_path, tmp_path / 'clips', '0000000c--ab12cd34ef', now=opened)


@pytest.mark.parametrize('position,segments,last,expected', [
  (425., range(10), 60., (245., 485.)),  # three minutes before, one after
  (30., range(3), 60., (0., 90.)),  # pressed right after starting
  (425., range(8), 20., (245., 440.)),  # parked 15 s after the press
  (425., (5, 6, 7, 8), 60., (300., 485.)),  # older footage already deleted
  (425., (3, 4, 6, 7, 8), 60., (360., 485.)),  # never spans a gap
  (420.2, range(7), 60., (240.2, 420.)),  # pressed as the last segment closed
  (425., (0, 1), 60., None),
])
def test_range(tmp_path, position, segments, last, expected):
  record(tmp_path, segments)
  result = clip_range(tmp_path, Note(ROUTE, position, 0.), seconds=lambda _: last)
  assert result == (pytest.approx(expected) if expected else None)


def test_waits_for_recording_to_close_then_uses_note_once(tmp_path, monkeypatch):
  monkeypatch.setattr(drive_clips, 'video_seconds', lambda _: 60.)
  record(tmp_path, range(6), lock=5)
  clips = tmp_path / 'clips'
  assert note_press(tmp_path, clips, ROUTE)
  assert list(take_pending(tmp_path, clips)) == []
  assert len(list((clips / '.pending').glob('*.json'))) == 1
  (tmp_path / f'{ROUTE}--5/rlog.lock').unlink()
  (note, start, end, name), = take_pending(tmp_path, clips)
  assert note.route == ROUTE and start == pytest.approx(120., abs=.1) and end > 300. and name.startswith('drive-clip-') and name.endswith('.mp4')
  assert list(take_pending(tmp_path, clips)) == []


def test_bad_notes_are_dropped(tmp_path):
  folder = tmp_path / 'clips/.pending'
  folder.mkdir(parents=True)
  (folder / '1.json').write_text('{')
  (folder / '2.json').write_text(json.dumps({'route': '../../etc', 'position': 1, 'pressed_at': 1}))
  assert list(take_pending(tmp_path, tmp_path / 'clips')) == [] and os.listdir(folder) == []


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='ffmpeg required')
def test_real_segments_become_one_clip(tmp_path, monkeypatch):
  """Real HEVC segments through athenad's own queue and encoder, with a short last segment."""
  from openpilot.common.hardware.hw import Paths
  from openpilot.system.athena import athenad
  monkeypatch.setattr(Paths, 'log_root', staticmethod(lambda: str(tmp_path)))
  for number, seconds in ((0, 60), (1, 60), (2, 60), (3, 60), (4, 30)):
    folder = tmp_path / f'{ROUTE}--{number}'
    folder.mkdir()
    made = subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', f'testsrc=size=128x96:rate=20:duration={seconds}', '-c:v', 'libx265',
                           '-preset', 'ultrafast', '-x265-params', 'log-level=none', '-f', 'hevc', str(folder / CAMERA)], capture_output=True)
    if made.returncode:
      pytest.skip('ffmpeg has no HEVC encoder')
  clips = athenad.VideoClips()
  opened = (tmp_path / f'{ROUTE}--4').stat().st_mtime
  assert note_press(tmp_path, clips.clip_path, ROUTE, now=opened + 10)
  clips._queue_wheel_clips()
  request, = clips._requests()
  assert (request.source_start_time, request.source_end_time) == (pytest.approx(70, abs=.1), 270)
  monkeypatch.setattr(athenad, 'die_with_parent', lambda: None)
  output = os.path.join(clips.clip_path, request.filename)
  first = int(request.source_start_time // 60)
  clips._encode(request, clips._source_inputs(request.route, request.camera, request.source_start_time, request.source_end_time), output,
                request.source_start_time - first * 60, request.source_end_time - request.source_start_time)
  probe = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', output], capture_output=True, text=True)
  assert float(probe.stdout) == pytest.approx(200, abs=.3)


def test_worker_waits_for_the_drive_to_end(tmp_path, monkeypatch):
  from openpilot.common.hardware.hw import Paths
  from openpilot.system.athena import athenad
  monkeypatch.setattr(Paths, 'log_root', staticmethod(lambda: str(tmp_path)))
  monkeypatch.setattr(drive_clips, 'video_seconds', lambda _: 60.)
  record(tmp_path, range(3))
  clips = athenad.VideoClips()
  assert note_press(tmp_path, clips.clip_path, ROUTE)

  class Done(BaseException):
    pass
  driving = iter((True, True, False, False))
  encoded = []

  def driving_now():
    try:
      return next(driving)
    except StopIteration:
      raise Done from None

  def encode(*args):
    encoded.append(args)
    if len(encoded) == 1:
      raise athenad.ClipPaused  # the car started again
  monkeypatch.setattr(athenad.VideoClips, '_driving', staticmethod(driving_now))
  monkeypatch.setattr(athenad.VideoClips, '_encode', encode)
  monkeypatch.setattr(athenad, 'die_with_parent', lambda: None)
  monkeypatch.setattr(athenad.time, 'sleep', lambda _: None)
  with pytest.raises(Done):
    clips.worker()
  assert len(encoded) == 2  # paused once, kept its place, then tried again
