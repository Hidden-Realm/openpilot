"""Read-only access to the finished clips athenad keeps on the device."""
import os
import re
import stat

from openpilot.common.hardware.hw import Paths
from openpilot.starpilot.drive_clips import clip_folder

CLIP_NAME = re.compile(r'[\w\-][\w\-. ]{0,127}\.mp4\Z')
MAX_CLIPS = 200


class ClipLease:
  """The open file is the identity: replacing or deleting the clip never mixes two videos."""
  def __init__(self, fd):
    self.video_fd = fd
    self.size = os.fstat(fd).st_size
    self.source = self

  def current(self):
    return os.fstat(self.video_fd).st_size == self.size

  def close(self):
    if self.video_fd >= 0:
      os.close(self.video_fd)
      self.video_fd = -1


def open_clip(name) -> ClipLease:
  if not CLIP_NAME.match(name):
    raise ValueError('Invalid clip name')
  folder = os.open(clip_folder(Paths.log_root()), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
  try:
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
  finally:
    os.close(folder)
  if not stat.S_ISREG(os.fstat(fd).st_mode):
    os.close(fd)
    raise ValueError('Not a clip')
  return ClipLease(fd)


def _count(path, suffix):
  try:
    return sum(name.endswith(suffix) and not name.startswith('.') for name in os.listdir(path))
  except OSError:
    return 0


def listing():
  folder, clips = clip_folder(Paths.log_root()), []
  try:
    with os.scandir(folder) as entries:
      for entry in entries:
        if CLIP_NAME.match(entry.name) and entry.is_file(follow_symlinks=False):
          info = entry.stat(follow_symlinks=False)
          clips.append({'name': entry.name, 'size': info.st_size, 'time': int(info.st_mtime)})
  except FileNotFoundError:
    pass
  clips.sort(key=lambda clip: (clip['time'], clip['name']), reverse=True)
  return {'schemaVersion': 1, 'clips': clips[:MAX_CLIPS],
          'waiting': _count(os.path.join(folder, '.pending'), '.json') + _count(os.path.join(folder, '.queue'), '.mp4')}
