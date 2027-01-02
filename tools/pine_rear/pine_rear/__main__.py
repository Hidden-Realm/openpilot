"""The program: a window, or with ``--no-window`` only its work, which is told in the console."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

from pine_rear import VERSION
from pine_rear.saved import Saved, folder


def main() -> int:
  parser = argparse.ArgumentParser(prog="pine-rear-camera", description="Watches the road behind for PINE.")
  parser.add_argument("video", type=Path, nargs="?", help="a recording, or any video of 1920 by 1080, in place of the camera")
  parser.add_argument("--no-window", action="store_true")
  parser.add_argument("--tray", action="store_true", help="begin without the window")
  parser.add_argument("--connect", action="store_true", help="send even a recording to the comma: only for tests")
  parser.add_argument("--seconds", type=float, help="end after this long")
  parser.add_argument("--version", action="version", version=VERSION)
  chosen = parser.parse_args()
  folder().mkdir(parents=True, exist_ok=True)
  from pine_rear.engine import Engine
  from pine_rear.journal import Journal
  engine = Engine(Saved.read(), video=chosen.video, connect=chosen.connect or None)
  if not chosen.no_window:
    from PySide6.QtCore import QLockFile, QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox

    from pine_rear import window
    app = QApplication(sys.argv[:1])
    only = QLockFile(str(folder() / "open"))
    if not only.tryLock(200):
      QMessageBox.information(None, "PINE Rear Camera", "It is open already. Look for it in the tray, next to the clock.")
      return 1
    if chosen.seconds:
      QTimer.singleShot(int(chosen.seconds * 1000), app.quit)
    journal = Journal(engine, folder() / "log.txt")
    try:
      return window.run(engine, in_tray=chosen.tray)
    finally:
      journal.close()
  engine.start()
  journal = Journal(engine, folder() / "log.txt")
  began = time.monotonic()
  try:
    while chosen.seconds is None or time.monotonic() - began < chosen.seconds:
      time.sleep(2.0)
      status, view = engine.status, engine.view
      print(f"camera {status.camera} {view.rate:.0f}/s, detector {status.detector} {status.took * 1000:.0f} ms,",
            f"comma {status.link.what} {status.link.over}, {view.speed:.1f} m/s,",
            f"{len(view.cars)} cars {[car[1:4] for car in view.cars]} {status.trouble}", flush=True)
      if status.camera == "ended":
        break
  except KeyboardInterrupt:
    pass
  finally:
    engine.close()
    journal.close()
  return 0


if __name__ == "__main__":
  sys.exit(main())
