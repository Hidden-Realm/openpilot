"""The few OpenGL ES 3 calls the drive view needs, straight from the system library.

The comma's Raylib has no 3D meshes. This stays inside the renderer's own GL context and
puts back every state Raylib assumes, so the rest of the screen draws as if it never ran.
"""

from __future__ import annotations

import ctypes as C

import numpy as np

VERSION = "#version 300 es\nprecision highp float;\nprecision highp int;\n"

ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER, PIXEL_PACK_BUFFER = 0x8892, 0x8893, 0x88EB
STATIC_DRAW, STREAM_DRAW = 0x88E4, 0x88E0
FLOAT, BYTE, UNSIGNED_BYTE, UNSIGNED_SHORT = 0x1406, 0x1400, 0x1401, 0x1403
TRIANGLES = 0x0004
BLEND, DEPTH_TEST, CULL_FACE, SCISSOR_TEST = 0x0BE2, 0x0B71, 0x0B44, 0x0C11
SRC_ALPHA, ONE_MINUS_SRC_ALPHA, ONE = 0x0302, 0x0303, 1
COLOR_BUFFER_BIT, DEPTH_BUFFER_BIT = 0x4000, 0x0100
FRAMEBUFFER, READ_FRAMEBUFFER, DRAW_FRAMEBUFFER, RENDERBUFFER = 0x8D40, 0x8CA8, 0x8CA9, 0x8D41
COLOR_ATTACHMENT0, DEPTH_ATTACHMENT = 0x8CE0, 0x8D00
FRAMEBUFFER_COMPLETE = 0x8CD5
RGBA8, DEPTH_COMPONENT24, RGBA = 0x8058, 0x81A6, 0x1908
TEXTURE_2D, TEXTURE0 = 0x0DE1, 0x84C0
LINEAR, CLAMP_TO_EDGE, NEAREST = 0x2601, 0x812F, 0x2600
MIN_FILTER, MAG_FILTER, WRAP_S, WRAP_T = 0x2801, 0x2800, 0x2802, 0x2803
VERTEX_SHADER, FRAGMENT_SHADER = 0x8B31, 0x8B30
COMPILE_STATUS, LINK_STATUS, MAX_SAMPLES = 0x8B81, 0x8B82, 0x8D57

_I, _U, _F, _P, _S = C.c_int, C.c_uint, C.c_float, C.c_void_p, C.c_ssize_t
_IDS = C.POINTER(C.c_uint)
_CALLS = {
  "glCreateShader": (_U, [_U]), "glShaderSource": (None, [_U, _I, C.POINTER(C.c_char_p), C.POINTER(_I)]),
  "glCompileShader": (None, [_U]), "glGetShaderiv": (None, [_U, _U, C.POINTER(_I)]),
  "glGetShaderInfoLog": (None, [_U, _I, C.POINTER(_I), C.c_char_p]), "glDeleteShader": (None, [_U]),
  "glCreateProgram": (_U, []), "glAttachShader": (None, [_U, _U]), "glLinkProgram": (None, [_U]),
  "glGetProgramiv": (None, [_U, _U, C.POINTER(_I)]), "glDeleteProgram": (None, [_U]), "glUseProgram": (None, [_U]),
  "glGetUniformLocation": (_I, [_U, C.c_char_p]),
  "glUniform1f": (None, [_I, _F]), "glUniform2f": (None, [_I, _F, _F]), "glUniform3f": (None, [_I, _F, _F, _F]),
  "glUniform4f": (None, [_I, _F, _F, _F, _F]), "glUniform4fv": (None, [_I, _I, _P]),
  "glUniformMatrix4fv": (None, [_I, _I, C.c_ubyte, _P]),
  "glGenVertexArrays": (None, [_I, _IDS]), "glDeleteVertexArrays": (None, [_I, _IDS]), "glBindVertexArray": (None, [_U]),
  "glGenBuffers": (None, [_I, _IDS]), "glDeleteBuffers": (None, [_I, _IDS]), "glBindBuffer": (None, [_U, _U]),
  "glBufferData": (None, [_U, _S, _P, _U]), "glBufferSubData": (None, [_U, _S, _S, _P]),
  "glEnableVertexAttribArray": (None, [_U]), "glVertexAttribPointer": (None, [_U, _I, _U, C.c_ubyte, _I, _P]),
  "glDrawElements": (None, [_U, _I, _U, _P]), "glDrawArrays": (None, [_U, _I, _I]),
  "glGenFramebuffers": (None, [_I, _IDS]), "glDeleteFramebuffers": (None, [_I, _IDS]), "glBindFramebuffer": (None, [_U, _U]),
  "glGenRenderbuffers": (None, [_I, _IDS]), "glDeleteRenderbuffers": (None, [_I, _IDS]), "glBindRenderbuffer": (None, [_U, _U]),
  "glRenderbufferStorageMultisample": (None, [_U, _I, _U, _I, _I]),
  "glFramebufferRenderbuffer": (None, [_U, _U, _U, _U]), "glFramebufferTexture2D": (None, [_U, _U, _U, _U, _I]),
  "glCheckFramebufferStatus": (_U, [_U]), "glBlitFramebuffer": (None, [_I] * 8 + [_U, _U]),
  "glInvalidateFramebuffer": (None, [_U, _I, C.POINTER(_U)]),
  "glGenTextures": (None, [_I, _IDS]), "glDeleteTextures": (None, [_I, _IDS]), "glBindTexture": (None, [_U, _U]),
  "glTexImage2D": (None, [_U, _I, _I, _I, _I, _I, _U, _U, _P]), "glTexParameteri": (None, [_U, _U, _I]),
  "glActiveTexture": (None, [_U]),
  "glViewport": (None, [_I] * 4), "glClearColor": (None, [_F] * 4), "glClear": (None, [_U]),
  "glEnable": (None, [_U]), "glDisable": (None, [_U]), "glDepthMask": (None, [C.c_ubyte]),
  "glBlendFunc": (None, [_U, _U]), "glBlendFuncSeparate": (None, [_U] * 4), "glGetIntegerv": (None, [_U, C.POINTER(_I)]), "glGetError": (_U, []),
  "glReadPixels": (None, [_I] * 4 + [_U, _U, _P]),
}


def load():
  """The GL functions under their short names (``gl.Clear`` is ``glClear``)."""
  library = None
  for name in ("libGLESv2.so", "libGLESv2.so.2"):
    try:
      library = C.CDLL(name)
      break
    except OSError:
      continue
  if library is None:
    raise RuntimeError("OpenGL ES library unavailable")
  functions = type("GL", (), {})()
  for name, (result, arguments) in _CALLS.items():
    function = getattr(library, name)
    function.restype, function.argtypes = result, arguments
    setattr(functions, name[2:], function)
  return functions


def take_errors(gl) -> list[int]:
  """Every error the driver is holding. It keeps them until someone asks, so ones raised elsewhere stay for hours."""
  errors: list[int] = []
  while len(errors) < 16 and (error := gl.GetError()):
    errors.append(error)
  return errors


def _new(generate) -> int:
  value = C.c_uint(0)
  generate(1, C.byref(value))
  if not value.value:
    raise RuntimeError("OpenGL could not create an object")
  return value.value


def _free(delete, value: int) -> None:
  if value:
    delete(1, C.byref(C.c_uint(value)))


class Program:
  def __init__(self, gl, vertex: str, fragment: str):
    self.gl, self.id = gl, 0
    self._locations: dict[str, int] = {}
    shaders = []
    try:
      for kind, source in ((VERTEX_SHADER, vertex), (FRAGMENT_SHADER, fragment)):
        shader = gl.CreateShader(kind)
        shaders.append(shader)
        gl.ShaderSource(shader, 1, C.byref(C.c_char_p((VERSION + source).encode())), None)
        gl.CompileShader(shader)
        status = C.c_int(0)
        gl.GetShaderiv(shader, COMPILE_STATUS, C.byref(status))
        if not status.value:
          log = C.create_string_buffer(1024)
          gl.GetShaderInfoLog(shader, 1024, None, log)
          raise RuntimeError(f"Drive view shader did not compile: {log.value.decode(errors='replace')}")
      self.id = gl.CreateProgram()
      for shader in shaders:
        gl.AttachShader(self.id, shader)
      gl.LinkProgram(self.id)
      status = C.c_int(0)
      gl.GetProgramiv(self.id, LINK_STATUS, C.byref(status))
      if not status.value:
        raise RuntimeError("Drive view shader did not link")
    except BaseException:
      self.close()
      raise
    finally:
      for shader in shaders:
        gl.DeleteShader(shader)

  def __getitem__(self, name: str) -> int:
    location = self._locations.get(name)
    if location is None:
      location = self._locations[name] = self.gl.GetUniformLocation(self.id, name.encode())
    return location

  def close(self) -> None:
    if self.id:
      self.gl.DeleteProgram(self.id)
      self.id = 0


class Mesh:
  """Indexed triangles; ``layout`` lists (components, type, normalized, byte offset) per attribute."""

  def __init__(self, gl, layout, stride: int, vertices, indices, *, dynamic: bool = False):
    self.gl, self.count = gl, len(indices)
    self.array = self.vertices = self.elements = 0
    self.size = vertices if isinstance(vertices, int) else vertices.nbytes
    try:
      self.array, self.vertices, self.elements = _new(gl.GenVertexArrays), _new(gl.GenBuffers), _new(gl.GenBuffers)
      gl.BindVertexArray(self.array)
      gl.BindBuffer(ARRAY_BUFFER, self.vertices)
      data = None if isinstance(vertices, int) else vertices.ctypes.data
      gl.BufferData(ARRAY_BUFFER, self.size, data, STREAM_DRAW if dynamic else STATIC_DRAW)
      for index, (components, kind, normalized, offset) in enumerate(layout):
        gl.EnableVertexAttribArray(index)
        gl.VertexAttribPointer(index, components, kind, normalized, stride, offset)
      gl.BindBuffer(ELEMENT_ARRAY_BUFFER, self.elements)
      indices = np.ascontiguousarray(indices, np.uint16)
      gl.BufferData(ELEMENT_ARRAY_BUFFER, indices.nbytes, indices.ctypes.data, STATIC_DRAW)
    except BaseException:
      self.close()
      raise
    finally:
      gl.BindVertexArray(0)
      gl.BindBuffer(ARRAY_BUFFER, 0)
      gl.BindBuffer(ELEMENT_ARRAY_BUFFER, 0)

  def update(self, vertices) -> None:
    gl = self.gl
    gl.BindBuffer(ARRAY_BUFFER, self.vertices)
    gl.BufferData(ARRAY_BUFFER, self.size, None, STREAM_DRAW)  # orphan, so a frame still being drawn is never waited for
    gl.BufferSubData(ARRAY_BUFFER, 0, vertices.nbytes, vertices.ctypes.data)
    gl.BindBuffer(ARRAY_BUFFER, 0)

  def draw(self, count: int | None = None, first: int = 0) -> None:
    self.gl.BindVertexArray(self.array)
    self.gl.DrawElements(TRIANGLES, self.count - first if count is None else count, UNSIGNED_SHORT, first * 2 or None)

  def close(self) -> None:
    _free(self.gl.DeleteVertexArrays, self.array)
    _free(self.gl.DeleteBuffers, self.vertices)
    _free(self.gl.DeleteBuffers, self.elements)
    self.array = self.vertices = self.elements = 0


class Target:
  """A multisampled scene buffer resolved into one texture."""

  def __init__(self, gl, width: int, height: int, samples: int = 4):
    self.gl, self.width, self.height = gl, width, height
    self.scene = self.resolved = self.color = self.depth = self.texture = 0
    limit = C.c_int(0)
    gl.GetIntegerv(MAX_SAMPLES, C.byref(limit))
    self.samples = max(0, min(samples, limit.value))
    try:
      self.scene, self.resolved = _new(gl.GenFramebuffers), _new(gl.GenFramebuffers)
      self.color, self.depth = _new(gl.GenRenderbuffers), _new(gl.GenRenderbuffers)
      for buffer, storage in ((self.color, RGBA8), (self.depth, DEPTH_COMPONENT24)):
        gl.BindRenderbuffer(RENDERBUFFER, buffer)
        gl.RenderbufferStorageMultisample(RENDERBUFFER, self.samples, storage, width, height)
      gl.BindFramebuffer(FRAMEBUFFER, self.scene)
      gl.FramebufferRenderbuffer(FRAMEBUFFER, COLOR_ATTACHMENT0, RENDERBUFFER, self.color)
      gl.FramebufferRenderbuffer(FRAMEBUFFER, DEPTH_ATTACHMENT, RENDERBUFFER, self.depth)
      complete = gl.CheckFramebufferStatus(FRAMEBUFFER) == FRAMEBUFFER_COMPLETE
      self.texture = _new(gl.GenTextures)
      gl.BindTexture(TEXTURE_2D, self.texture)
      gl.TexImage2D(TEXTURE_2D, 0, RGBA8, width, height, 0, RGBA, UNSIGNED_BYTE, None)
      for name, value in ((MIN_FILTER, LINEAR), (MAG_FILTER, LINEAR), (WRAP_S, CLAMP_TO_EDGE), (WRAP_T, CLAMP_TO_EDGE)):
        gl.TexParameteri(TEXTURE_2D, name, value)
      gl.BindFramebuffer(FRAMEBUFFER, self.resolved)
      gl.FramebufferTexture2D(FRAMEBUFFER, COLOR_ATTACHMENT0, TEXTURE_2D, self.texture, 0)
      if not complete or gl.CheckFramebufferStatus(FRAMEBUFFER) != FRAMEBUFFER_COMPLETE:
        raise RuntimeError("Drive view render target unavailable")
    except BaseException:
      self.close()
      raise
    finally:
      gl.BindFramebuffer(FRAMEBUFFER, 0)
      gl.BindRenderbuffer(RENDERBUFFER, 0)
      gl.BindTexture(TEXTURE_2D, 0)

  def begin(self) -> None:
    self.gl.BindFramebuffer(FRAMEBUFFER, self.scene)
    self.gl.Viewport(0, 0, self.width, self.height)

  def resolve(self) -> None:
    gl = self.gl
    gl.BindFramebuffer(READ_FRAMEBUFFER, self.scene)
    gl.BindFramebuffer(DRAW_FRAMEBUFFER, self.resolved)
    gl.BlitFramebuffer(0, 0, self.width, self.height, 0, 0, self.width, self.height, COLOR_BUFFER_BIT, NEAREST)
    # Tile-based GPUs then never write the large multisampled buffers to memory.
    gl.InvalidateFramebuffer(READ_FRAMEBUFFER, 2, (C.c_uint * 2)(COLOR_ATTACHMENT0, DEPTH_ATTACHMENT))
    gl.BindFramebuffer(FRAMEBUFFER, 0)

  def blank(self) -> bool:
    """Whether the finished picture has nothing in it. Waits for the GPU, so only for the first frame."""
    gl, pixel = self.gl, (C.c_ubyte * 4)()
    gl.BindBuffer(PIXEL_PACK_BUFFER, 0)
    gl.BindFramebuffer(FRAMEBUFFER, self.resolved)
    gl.ReadPixels(self.width // 2, self.height // 2, 1, 1, RGBA, UNSIGNED_BYTE, pixel)
    gl.BindFramebuffer(FRAMEBUFFER, 0)
    return not any(pixel[:3])

  def close(self) -> None:
    gl = self.gl
    for framebuffer in (self.scene, self.resolved):
      _free(gl.DeleteFramebuffers, framebuffer)
    for buffer in (self.color, self.depth):
      _free(gl.DeleteRenderbuffers, buffer)
    _free(gl.DeleteTextures, self.texture)
    self.scene = self.resolved = self.color = self.depth = self.texture = 0


def restore(gl) -> None:
  """The state Raylib set up once and relies on."""
  gl.BindVertexArray(0)
  gl.BindBuffer(ARRAY_BUFFER, 0)
  gl.BindBuffer(ELEMENT_ARRAY_BUFFER, 0)
  gl.UseProgram(0)
  gl.Disable(DEPTH_TEST)
  gl.DepthMask(1)
  gl.Enable(CULL_FACE)
  gl.Enable(BLEND)
  gl.BlendFunc(SRC_ALPHA, ONE_MINUS_SRC_ALPHA)
  gl.BindFramebuffer(FRAMEBUFFER, 0)
