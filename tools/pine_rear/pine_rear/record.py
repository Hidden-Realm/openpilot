"""Keeps the rear camera's pictures, and what the comma said about the car meanwhile, in this computer's own Videos folder.

Nothing is sent anywhere. A recording can be opened in this program instead of the camera: everything then happens again as it did
on the road, which is how something that went wrong there can be found at home.
"""

from __future__ import annotations

import json
from pathlib import Path
import queue
import shutil
import threading
import time

import cv2
import numpy as np

KEEP_FREE = 5 << 30  # bytes on the disk
KINDS = (("avc1", cv2.CAP_MSMF), ("avc1", cv2.CAP_ANY), ("mp4v", cv2.CAP_ANY))


class Recorder:
  def __init__(self, folder: Path, rate: float = 30.0):
    folder.mkdir(parents=True, exist_ok=True)
    self.path = folder / time.strftime("rear %Y-%m-%d %H-%M-%S.mp4")
    self._rate = min(max(rate, 5.0), 60.0)
    self._left: queue.Queue = queue.Queue(12)
    self.trouble = ""
    self.pictures = 0
    self._notes = open(self.path.with_suffix(".jsonl"), "w", encoding="utf-8")
    self._lock = threading.Lock()
    self._thread = threading.Thread(target=self._run, daemon=True, name="recorder")
    self._thread.start()

  def picture(self, picture: np.ndarray, taken: float) -> None:
    """Without waiting: when the disk is slow a picture is left out."""
    try:
      self._left.put_nowait((picture, taken))
    except queue.Full:
      pass

  def car(self, message: dict, at: float) -> None:
    self._note({"at": round(at, 4), "car": message})

  def _note(self, entry: dict) -> None:
    with self._lock:
      if not self._notes.closed:
        self._notes.write(json.dumps(entry, separators=(",", ":")) + "\n")

  def _run(self) -> None:
    video = None
    while (next_ := self._left.get()) is not None:
      picture, taken = next_
      if self.trouble:
        continue
      if video is None:
        tall, wide = picture.shape[:2]
        for kind, way in KINDS:
          video = cv2.VideoWriter(str(self.path), way, cv2.VideoWriter.fourcc(*kind), self._rate, (wide, tall))
          if video.isOpened():
            break
        else:
          self.trouble = "Windows cannot write a video here"
          continue
      video.write(picture)
      self.pictures += 1
      self._note({"picture": round(taken, 4)})
      if self.pictures % 300 == 0 and shutil.disk_usage(self.path.parent).free < KEEP_FREE:
        self.trouble = "The disk is nearly full"
    if video is not None:
      video.release()

  def close(self) -> None:
    self._left.put(None)
    self._thread.join(10.0)
    with self._lock:
      self._notes.close()
