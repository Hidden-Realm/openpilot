from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[2])]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
