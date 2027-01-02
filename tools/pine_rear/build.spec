# The program in a folder of its own, for Windows: pyinstaller --noconfirm build.spec
from pathlib import Path
import sys

here = Path(SPECPATH)
root = here.parents[1]
sys.path[:0] = [str(here), str(root)]

from pine_rear.detector import MODEL, any_size

any_size()
sense = "openpilot/starpilot/pine/sense/assets"
data = [(str(MODEL), "pine_rear"), *((str(root / sense / name), sense) for name in ("faces.onnx", "LICENSE", "README.md"))]
icon = here / "build" / "icon.ico"
icon.parent.mkdir(exist_ok=True)

# Whose work is in it, with their licenses
from importlib import metadata

notice = ["PINE Rear Camera is part of openpilot's fork PINE, under the MIT License. It contains:", ""]
for name in ("numpy", "opencv-python-headless", "onnxruntime-directml", "onnxruntime", "cv2-enumerate-cameras", "PySide6-Essentials", "shiboken6", "pyinstaller"):
  try:
    found = metadata.distribution(name)
  except metadata.PackageNotFoundError:
    continue
  about = found.metadata
  notice.append(f"{about['Name']} {found.version}: {about.get('License-Expression') or about.get('License') or 'see its page'} ({about.get('Home-page') or 'https://pypi.org/project/' + name})"[:300])
  for file in found.files or ():
    if any(word in file.name.lower() for word in ("license", "copying", "notice")) and file.locate().is_file():
      data.append((str(file.locate()), f"licenses/{name}"))
notice += ["", "Qt and PySide6 are used under the LGPL 3; their libraries are separate files here and may be replaced. Python: the PSF license.",
           "The vehicle detector is YOLOX (Apache 2.0), see openpilot/starpilot/pine/sense/assets."]
(here / "build" / "THIRD_PARTY.txt").write_text("\n".join(notice), encoding="utf-8")
data.append((str(here / "build" / "THIRD_PARTY.txt"), "licenses"))

from PySide6.QtGui import QGuiApplication

app = QGuiApplication.instance() or QGuiApplication(["build", "-platform", "offscreen"])
from pine_rear.window import icon as drawn

drawn().pixmap(64, 64).save(str(icon))

work = Analysis([str(here / "start.py")], pathex=[str(here), str(root)], datas=data, hiddenimports=["openpilot.starpilot.pine.sense.faces"],
                excludes=["tkinter", "matplotlib", "onnx", "onnxruntime.quantization", "onnxruntime.transformers", "sympy", "scipy", "PySide6.QtNetwork",
                          "PySide6.QtQml", "PySide6.QtQuick", "PIL", "pytest"])
# What Qt and OpenCV bring along for videos on the web, 3D and other things that are not used here
unused = ("opengl32sw", "Qt6Quick", "Qt6Qml", "Qt6Pdf", "Qt6VirtualKeyboard", "translations")
work.binaries = [one for one in work.binaries if not any(name.lower() in one[0].lower() for name in unused)]
work.datas = [one for one in work.datas if "translations" not in one[0].lower()]
pyz = PYZ(work.pure)
exe = EXE(pyz, work.scripts, [], exclude_binaries=True, name="PINE Rear Camera", console=False, icon=str(icon), upx=False)
COLLECT(exe, work.binaries, work.datas, name="PINE Rear Camera", upx=False)
