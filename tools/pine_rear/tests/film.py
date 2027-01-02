"""Writes the calculated road as a recording: python film.py target.mp4 [seconds]"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[2])]


def write(target: Path, film) -> None:
  """Without what the comma said then: whoever plays it says that."""
  video = None
  for picture in film.pictures:
    picture = cv2.imdecode(picture, cv2.IMREAD_COLOR)
    if video is None:
      video = cv2.VideoWriter(str(target), cv2.VideoWriter.fourcc(*"mp4v"), film.rate, picture.shape[1::-1])
    video.write(picture)
  video.release()
  target.with_suffix(".jsonl").write_text("".join(json.dumps({"picture": round(at, 4)}) + "\n" for at in film.times), encoding="utf-8")


if __name__ == "__main__":
  from drive import busy_road
  write(Path(sys.argv[1]), busy_road(float(sys.argv[2]) if len(sys.argv) > 2 else 8.0, curved=False))
