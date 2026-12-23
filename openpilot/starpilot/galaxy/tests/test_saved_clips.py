import os

import pytest

from openpilot.common.hardware.hw import Paths
from openpilot.starpilot.galaxy import saved_clips


@pytest.fixture
def folder(tmp_path, monkeypatch):
  monkeypatch.setattr(Paths, 'log_root', staticmethod(lambda: str(tmp_path)))
  monkeypatch.setattr(saved_clips, 'clip_folder', lambda root: os.path.join(root, 'clips'))
  return tmp_path / 'clips'


def test_listing_without_clips(folder):
  assert saved_clips.listing() == {'schemaVersion': 1, 'clips': [], 'waiting': 0}


def test_listing_shows_finished_clips_and_counts_waiting_ones(folder):
  for name in ('.pending', '.queue'):
    (folder / name).mkdir(parents=True)
  (folder / '.pending/1.json').write_text('{}')
  (folder / '.pending/.2.json').write_text('{}')
  (folder / '.queue/b.mp4').write_text('{}')
  (folder / '.half.mp4').write_bytes(b'x')
  (folder / 'notes.txt').write_bytes(b'x')
  for age, name in ((20, 'old.mp4'), (10, 'new.mp4')):
    (folder / name).write_bytes(b'xy')
    os.utime(folder / name, (1000 - age, 1000 - age))
  result = saved_clips.listing()
  assert [clip['name'] for clip in result['clips']] == ['new.mp4', 'old.mp4'] and result['waiting'] == 2


def test_only_finished_clips_open(folder):
  folder.mkdir()
  (folder / 'a.mp4').write_bytes(b'video')
  (folder.parent / 'secret.mp4').write_bytes(b'no')
  (folder / 'link.mp4').symlink_to(folder.parent / 'secret.mp4')
  (folder / 'dir.mp4').mkdir()
  lease = saved_clips.open_clip('a.mp4')
  assert (lease.size, os.pread(lease.video_fd, 9, 0), lease.source.current()) == (5, b'video', True)
  lease.close()
  for name in ('../secret.mp4', 'link.mp4', 'dir.mp4', '.half.mp4', 'a.txt', 'missing.mp4', 'a.mp4/..'):
    with pytest.raises((OSError, ValueError)):
      saved_clips.open_clip(name)
