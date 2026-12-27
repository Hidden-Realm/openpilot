"""The native drawing routine makes the same picture as Python does without it."""
import ctypes as C
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.starpilot.pine import gl as api, native
from openpilot.starpilot.pine.renderer import Renderer

SOURCE = native.LIBRARY.with_name("draw.c")
SET = {"Uniform1f", "Uniform2f", "Uniform3f", "Uniform4f", "UniformMatrix4fv"}


class Recorder:
  """OpenGL as a list of calls."""
  def __init__(self):
    self.calls = []
    for name in native.CALLS:
      result, arguments = api._CALLS["gl" + name]
      setattr(self, name, C.CFUNCTYPE(result, *(C.c_void_p if hasattr(kind, "contents") else kind for kind in arguments))(self._take(name)))

  def _take(self, name):
    def call(*values):
      if name == "UniformMatrix4fv":
        values = values[0], tuple(np.ctypeslib.as_array(C.cast(values[3], C.POINTER(C.c_float)), (16,)).tolist())
      self.calls.append((name, *values))
    return call

  def drawn(self):
    """Every draw call with all that was set when it was made, however often it was set."""
    state, result = {}, []
    for name, *values in self.calls:
      if name in SET:
        state[state.get("UseProgram"), values[0]] = tuple(values[1:])
      elif name.startswith("Draw"):
        result.append((name, values, dict(state)))
      elif name in ("Enable", "Disable"):
        state["on", values[0]] = name == "Enable"
      elif name == "BindFramebuffer":
        state[name, values[0]] = values[1]
      elif name not in ("BlitFramebuffer", "InvalidateFramebuffer"):
        state[name] = tuple(values) if len(values) > 1 else values[0]
      else:
        result.append((name, values[:-1] if name.startswith("Inv") else values, {}))
    return result


def program(number, names):
  return type("Program", (dict,), {"id": number})({name: 100 * number + index for index, name in enumerate(names)})


@pytest.fixture
def lists():
  random = np.random.default_rng(4)
  layers, models = np.zeros(6, native.LAYER), np.zeros(9, native.MODEL)
  for rows in (layers, models):
    for name in rows.dtype.names:
      values = random.integers(1, 5, rows[name].shape) if rows[name].dtype.kind in "iu" else random.integers(0, 3, rows[name].shape) / 4
      rows[name] = values  # few different values, so that some stay the same from one to the next
  layers["count"] *= 6
  return layers, models


@pytest.mark.skipif(shutil.which("cc") is None, reason="no compiler")
def test_native_and_python_draw_the_same(tmp_path, lists):
  path = tmp_path / "libpine_draw.so"
  subprocess.run(["cc", "-O2", "-std=c11", "-Wall", "-Werror", "-shared", "-fPIC", "-o", str(path), str(SOURCE)], check=True)
  view = Renderer.__new__(Renderer)
  view.width, view.height = 1280, 720
  view.sky, view.strips = program(1, ["horizon", "back"]), program(2, ["camera", "place", "part"])
  view.models = program(3, ["camera", "eye", "place", "heading", "paint", "fade", "glow"])
  view.empty = SimpleNamespace(array=77)
  target = api.Target.__new__(api.Target)
  target.width, target.height, target.scene, target.resolved = 1280, 720, 5, 6
  view.target = target
  frame = view._fixed()
  frame[0]["level"], frame[0]["viewer"] = 0.25, (1.0, 2.0, 3.0)
  frame[0]["camera"] = np.arange(16) / 8
  pictures = []
  for use_native in (True, False):
    recorder = Recorder()
    if use_native:
      draw = native.load(recorder, path)
      assert draw is not None
      draw(frame, *lists)
    else:
      real = view.gl = target.gl = recorder
      invalidate = real.InvalidateFramebuffer
      real.InvalidateFramebuffer = lambda kind, count, which, call=invalidate: call(kind, count, C.cast(which, C.c_void_p))
      view._draw(frame, *lists)
    pictures.append(recorder.drawn())
  assert len(pictures[0]) == 1 + 6 + 9 + 2
  for ours, other in zip(*pictures, strict=True):
    assert ours[0] == other[0] and [value or 0 for value in ours[1]] == [value or 0 for value in other[1]]
    assert ours[2] == other[2]


def test_the_comma_gets_a_library_that_needs_nothing_else():
  data = native.LIBRARY.read_bytes()
  assert data[:4] == b"\x7fELF" and data[4] == 2 and int.from_bytes(data[18:20], "little") == 183  # 64-bit ARM
  for name in (b"libc.so", b"libm.so", b"GLIBC"):
    assert name not in data


def test_a_library_that_does_not_fit_is_left_alone(tmp_path):
  broken = tmp_path / "libpine_draw.so"
  broken.write_bytes(b"not a library")
  assert native.load(Recorder(), broken) is None and native.load(Recorder(), tmp_path / "none.so") is None
