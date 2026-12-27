"""The drive view's one native routine: a whole picture's OpenGL calls in a single call from Python (draw.c).

Built for the comma by build.sh and kept in the repository, as the comma compiles nothing. Anywhere else, or if it does
not load, ``load`` gives None and the renderer makes the same calls itself.
"""

from __future__ import annotations

import ctypes as C
from pathlib import Path

import numpy as np

VERSION = 1  # of the interface, in draw.c
LIBRARY = Path(__file__).with_name("libpine_draw.so")
# In the order of the list in draw.c.
CALLS = ("UseProgram", "Uniform1f", "Uniform2f", "Uniform3f", "Uniform4f", "UniformMatrix4fv", "BindVertexArray", "DrawElements", "DrawArrays",
         "BindFramebuffer", "Viewport", "ClearColor", "Clear", "Enable", "Disable", "DepthMask", "BlendFuncSeparate", "BlitFramebuffer",
         "InvalidateFramebuffer")
FRAME = np.dtype([(name, "u4") for name in ("scene", "resolved", "sky", "strips", "models", "empty")] +
                 [(name, "i4") for name in ("horizon", "strip_camera", "strip_place", "strip_part", "model_camera", "eye", "place", "heading",
                                            "paint", "fade", "glow", "width", "height")] +
                 [("background", "f4", 3), ("level", "f4"), ("camera", "f4", 16), ("viewer", "f4", 3)])
LAYER = np.dtype([("array", "u4"), ("first", "i4"), ("count", "i4"), ("place", "f4", 4), ("part", "f4", 4)])
MODEL = np.dtype([("array", "u4"), ("count", "i4"), ("place", "f4", 4), ("heading", "f4", 2), ("paint", "f4", 3), ("fade", "f4"), ("glow", "f4", 4)])


class Draw:
  def __init__(self, library, gl):
    self._draw = library.pine_draw
    self._draw.restype = None
    self._draw.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_void_p, C.c_int]
    self._gl = (C.c_void_p * len(CALLS))(*(C.cast(getattr(gl, name), C.c_void_p).value for name in CALLS))

  def __call__(self, frame: np.ndarray, layers: np.ndarray, models: np.ndarray) -> None:
    self._draw(self._gl, frame.ctypes.data, layers.ctypes.data, len(layers), models.ctypes.data, len(models))


def load(gl, path: Path = LIBRARY) -> Draw | None:
  try:
    library = C.CDLL(str(path))
    if library.pine_draw_version() != VERSION:
      return None
    return Draw(library, gl)
  except (OSError, AttributeError, TypeError):
    return None
