"""Draws one ``Scene`` in 3D into a texture. Knows nothing about openpilot."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from openpilot.starpilot.pine import gl as api
from openpilot.starpilot.pine.scene import (ACTIVE, COLUMNS, DASHED, EDGE, IDLE, MAX_QUADS, MEDIAN, ROAD, ROWS, SHADOW, SOLID,
                                                                  STOP, STRIP_VALUES, SURFACE_ROWS, TINT_COUNT, TURN, WALK, YELLOW_PAINT, Scene)

MODELS = Path(__file__).with_name("assets") / "models.npz"
MODEL_STRIDE = 20
MODEL_LAYOUT = ((3, api.FLOAT, 0, 0), (4, api.BYTE, 1, 12), (4, api.UNSIGNED_BYTE, 1, 16))
STRIP_LAYOUT = ((3, api.FLOAT, 0, 0), (4, api.FLOAT, 0, 12))
DETAIL = 36.0  # m from the viewer beyond which vehicles are drawn from fewer triangles

BACKGROUND = (0.052, 0.057, 0.068)
FIELD_OF_VIEW = math.radians(34)
OWN_PAINT = (0.60, 0.64, 0.70)
VEHICLE_PAINT = (0.50, 0.53, 0.58)
FOG = (70.0, 120.0)  # m from the car: where the scene starts to fade, and where it is gone

FOG_FUNCTION = """
uniform vec2 fog;
float clearness(vec2 p) { return 1.0 - smoothstep(fog.x, fog.y, length(p)); }
"""

STRIP_VERTEX = """
layout(location = 0) in vec3 position;
layout(location = 1) in vec4 detail;
uniform mat4 camera;
uniform vec4 place;  // cosine and sine of its turn, then its shift
out vec3 world;
out vec2 cell;
flat out int kind;
out float alpha;
void main() {
  world = vec3(position.x * place.x - position.y * place.y + place.z, position.x * place.y + position.y * place.x + place.w, position.z);
  cell = detail.xy;
  kind = int(detail.z + 0.5);
  alpha = detail.w;
  gl_Position = camera * vec4(world, 1.0);
}
"""

STRIP_FRAGMENT = FOG_FUNCTION + """
in vec3 world;
in vec2 cell;
flat in int kind;
in float alpha;
uniform vec4 tint[12];
uniform vec4 part;  // how clearly all of it is drawn, from where to where our own mapped road begins, and from where on behind us
out vec4 color;
float dash(float along) {
  float phase = fract(along / 12.0) * 12.0;
  float edge = max(fwidth(along), 0.05);
  return smoothstep(0.0, edge, phase) * (1.0 - smoothstep(4.5 - edge, 4.5, phase));
}
void main() {
  int from = kind;
  int kind = from & 31;
  vec4 c = tint[kind < 16 ? kind : (kind & 8) != 0 ? 10 : 1];
  float a = alpha * c.a * clearness(world.xy) * part.x;
  if ((from & 96) == 32) c = vec4(c.rgb * 1.22, c.a);  // our own road looks the same wherever it is from
  if ((from & 64) != 0) a *= max(smoothstep(part.y, part.z, world.x), smoothstep(part.w, part.w + 8.0, -world.x));
  float across = abs(cell.x);
  float soft = max(fwidth(cell.x), 1e-4);
  if (kind >= 16) {
    // Paint that was read: bit 1 and 2 dashed on its left and right side, 4 two lines, 8 yellow.
    bool broken = (kind & (cell.x > 0.0 ? 1 : 2)) != 0;
    if ((kind & 4) != 0) a *= smoothstep(0.32 - soft, 0.32 + soft, across);
    else broken = (kind & 3) != 0;
    a *= 1.0 - smoothstep(1.0 - 1.6 * soft, 1.0, across);
    if (broken) a *= dash(cell.y);
  } else if (kind == 9) {
    // A painted median: slanted stripes, as on the road.
    float slant = (cell.y + 2.2 * cell.x) / 3.6;
    float line = max(fwidth(slant), 0.01);
    float stripe = smoothstep(0.0, line, fract(slant)) * (1.0 - smoothstep(0.22, 0.22 + line, fract(slant)));
    a *= mix(0.16, 1.0, stripe * (1.0 - smoothstep(0.25, 0.6, line)));
  } else if (kind == 11) {
    float bar = fract(cell.y / 1.2);
    float line = max(fwidth(cell.y / 1.2), 0.01);
    a *= mix(0.5, smoothstep(0.0, line, bar) * (1.0 - smoothstep(0.5, 0.5 + line, bar)), 1.0 - smoothstep(0.3, 0.8, line));
  } else if (kind == 8) {
    a *= 0.75 + 0.25 * across;
  } else if (kind == 0) {
    a *= 1.0 - smoothstep(0.985 - soft, 1.0, across);
  } else if (kind == 7) {
    // A soft contact shadow: cell is the position inside the quad, -1 to 1 both ways.
    vec2 d = max(abs(cell) - vec2(0.62, 0.80), 0.0) / vec2(0.38, 0.20);
    float s = clamp(1.0 - length(d), 0.0, 1.0);
    a *= s * s * (3.0 - 2.0 * s);
  } else {
    a *= 1.0 - smoothstep(1.0 - 1.6 * soft, 1.0, across);
    if (kind == 2) {
      a *= dash(cell.y);
    } else if (kind == 4 || kind == 5) {
      // The path: bright edges, a calmer middle and a slow pulse of light running ahead.
      c.rgb *= 0.80 + 0.32 * across * across;
      a *= 0.72 + 0.28 * across;
    }
  }
  if (a < 0.004) discard;
  color = vec4(c.rgb, a);
}
"""

MODEL_VERTEX = """
layout(location = 0) in vec3 position;
layout(location = 1) in vec4 packed_normal;
layout(location = 2) in vec4 tint;
uniform mat4 camera;
uniform vec4 place;    // x, y, z, scale
uniform vec2 heading;  // cos, sin
out vec3 world;
out vec3 normal;
out vec4 base;
flat out int material;
vec3 turn(vec3 v) { return vec3(v.x * heading.x - v.y * heading.y, v.x * heading.y + v.y * heading.x, v.z); }
void main() {
  material = int(packed_normal.w * 127.0 + 0.5);
  normal = turn(packed_normal.xyz);
  base = tint;
  world = turn(position * place.w) + place.xyz;
  gl_Position = camera * vec4(world, 1.0);
}
"""

MODEL_FRAGMENT = FOG_FUNCTION + """
in vec3 world;
in vec3 normal;
in vec4 base;
flat in int material;
uniform vec3 eye;
uniform vec3 paint;
uniform float fade;
uniform vec4 glow;  // tail, left, right, head
out vec4 color;
// A plain studio: a wide soft light overhead, a darker horizon and a dim floor.
vec3 studio(vec3 d) {
  float up = d.z;
  vec3 c = mix(vec3(0.05, 0.055, 0.065), vec3(0.20, 0.215, 0.24), smoothstep(-0.10, 0.35, up));
  c += vec3(0.62, 0.67, 0.75) * smoothstep(0.25, 1.0, up);
  c += vec3(0.16, 0.18, 0.21) * smoothstep(0.03, 0.10, up) * (1.0 - smoothstep(0.14, 0.34, up));
  return c;
}
void main() {
  vec3 n = normalize(normal);
  vec3 v = normalize(eye - world);
  float open_sky = base.a;
  vec3 albedo = material == 1 ? base.rgb * paint : base.rgb;
  float up = n.z * 0.5 + 0.5;
  vec3 ambient = mix(vec3(0.15, 0.16, 0.18), vec3(0.56, 0.59, 0.65), up * up) * open_sky;
  float key = max(dot(n, normalize(vec3(-0.45, 0.38, 0.80))), 0.0);
  vec3 light = ambient + vec3(0.58, 0.58, 0.57) * key * mix(0.5, 1.0, open_sky);
  if (material == 0) light *= 1.6;  // signs are reflective
  float facing = clamp(dot(n, v), 0.0, 1.0);
  float fresnel = pow(1.0 - facing, 5.0);
  float shine = material == 2 ? 0.07 + 0.60 * fresnel : material == 1 ? 0.055 + 0.42 * fresnel :
                material == 0 ? 0.0 : 0.05 + 0.35 * fresnel;
  vec3 c = albedo * light + studio(reflect(-v, n)) * shine * mix(0.35, 1.0, open_sky);
  if (material >= 4) {
    float on = material == 4 ? glow.x : material == 5 ? glow.y : material == 6 ? glow.z : glow.w;
    vec3 lamp = base.rgb / max(max(base.r, base.g), max(base.b, 0.01));
    c = mix(c, lamp * (0.95 + 0.35 * facing) + 0.22 * facing, clamp(on, 0.0, 1.0));
  }
  float a = world.z < -0.03 ? 0.0 : fade * clearness(world.xy);
  if (a < 0.004) discard;
  color = vec4(c, a);
}
"""

SKY_VERTEX = """
out vec2 at;
void main() {
  at = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
  gl_Position = vec4(at, 0.0, 1.0);
}
"""

SKY_FRAGMENT = """
in vec2 at;
uniform vec3 back;
uniform float horizon;
out vec4 color;
void main() {
  float ground = 1.0 - smoothstep(horizon - 1.25, horizon + 0.10, at.y);
  float glow = exp(-pow((at.y - horizon) / 0.34, 2.0)) * (1.0 - 0.45 * at.x * at.x);
  vec3 c = back * (0.80 + 0.95 * ground) + vec3(0.030, 0.034, 0.043) * glow;
  // One level of noise hides banding on a dark gradient.
  float noise = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5;
  color = vec4(c + noise / 255.0, 1.0);
}
"""

TINTS = {ROAD: (0.140, 0.150, 0.172, 0.96), SOLID: (0.86, 0.89, 0.94, 0.95), DASHED: (0.86, 0.89, 0.94, 0.95), EDGE: (0.40, 0.44, 0.51, 0.75),
         ACTIVE: (0.18, 0.47, 1.0, 0.88), IDLE: (0.50, 0.55, 0.63, 0.34), STOP: (0.95, 0.97, 1.0, 0.98), SHADOW: (0.0, 0.0, 0.0, 0.62),
         TURN: (0.95, 0.74, 0.22, 0.13), MEDIAN: (0.95, 0.74, 0.22, 0.42), YELLOW_PAINT: (0.98, 0.76, 0.20, 0.95), WALK: (0.86, 0.89, 0.94, 0.55)}


def look_at(eye, target):
  forward = np.subtract(target, eye).astype(float)
  forward /= np.linalg.norm(forward)
  right = np.cross(forward, (0, 0, 1))
  right /= np.linalg.norm(right)
  up = np.cross(right, forward)
  view = np.eye(4)
  view[0, :3], view[1, :3], view[2, :3] = right, up, -forward
  view[:3, 3] = -view[:3, :3] @ np.array(eye, float)
  return view


def perspective(field_of_view, aspect, near=1.0, far=260.0):
  scale = 1 / math.tan(field_of_view / 2)
  matrix = np.zeros((4, 4))
  matrix[0, 0], matrix[1, 1] = scale / aspect, scale
  matrix[2, 2], matrix[2, 3], matrix[3, 2] = (far + near) / (near - far), 2 * far * near / (near - far), -1
  return matrix


def strip_indices(rows: int, columns: int, quads: int):
  first = np.arange(columns - 1) * 2
  strip = np.stack([first, first + 2, first + 1, first + 1, first + 2, first + 3], axis=1).reshape(-1)
  strips = (strip[None] + np.arange(rows)[:, None] * columns * 2).reshape(-1)
  quad = np.array([0, 2, 1, 1, 2, 3])
  return np.concatenate([strips, (quad[None] + np.arange(quads)[:, None] * 4).reshape(-1) + rows * columns * 2]).astype(np.uint16)


class Renderer:
  def __init__(self, width: int, height: int, samples: int = 4, report=print):
    self.gl = gl = api.load()
    self.width, self.height, self._report = width, height, report
    self._closers = []
    self._checked = False
    # Errors the rest of the screen left behind are not ours and must not stop the view.
    if errors := api.take_errors(gl):
      report(f"pine: earlier graphics errors ignored: {self._codes(errors)}")
    try:
      self.target = self._own(self._make_target(samples))
      self.sky = self._own(api.Program(gl, SKY_VERTEX, SKY_FRAGMENT))
      self.strips = self._own(api.Program(gl, STRIP_VERTEX, STRIP_FRAGMENT))
      self.models = self._own(api.Program(gl, MODEL_VERTEX, MODEL_FRAGMENT))
      with np.load(MODELS) as arrays:
        self.meshes = {name[:-2]: self._own(api.Mesh(gl, MODEL_LAYOUT, MODEL_STRIDE, arrays[name], arrays[name[:-2] + "_i"]))
                       for name in arrays.files if name.endswith("_v")}
      size = (ROWS * COLUMNS * 2 + MAX_QUADS * 4) * STRIP_VALUES * 4
      self.ground = self._own(api.Mesh(gl, STRIP_LAYOUT, STRIP_VALUES * 4, size,
                                       strip_indices(ROWS, COLUMNS, MAX_QUADS), dynamic=True))
      self._layers: dict[tuple[str, int], api.Mesh] = {}  # the mapped and the remembered roads, each built once
      self._closers.append(self._drop_layers)
      self.empty = self._own(api.Mesh(gl, ((1, api.FLOAT, 0, 0),), 4, np.zeros(1, np.float32), np.zeros(1, np.uint16)))
      # GLES guarantees gl_VertexID, so the background needs no vertices of its own.
      self._tints = np.zeros((TINT_COUNT, 4), np.float32)
      for kind, tint in TINTS.items():
        self._tints[kind] = tint
      gl.UseProgram(self.strips.id)
      gl.Uniform4fv(self.strips["tint"], TINT_COUNT, self._tints.ctypes.data)
      gl.Uniform2f(self.strips["fog"], *FOG)
      gl.UseProgram(self.models.id)
      gl.Uniform2f(self.models["fog"], *FOG)
      gl.UseProgram(self.sky.id)
      gl.Uniform3f(self.sky["back"], *BACKGROUND)
      if errors := api.take_errors(gl):
        # The first picture decides whether this matters.
        report(f"pine: graphics errors during setup: {self._codes(errors)}")
    except BaseException:
      self.close()
      raise
    finally:
      api.restore(gl)

  @staticmethod
  def _codes(errors) -> str:
    return " ".join(f"{error:#x}" for error in errors)

  def _make_target(self, samples: int):
    """Smooth edges when the GPU can give them, plain ones when it can't."""
    try:
      target = api.Target(self.gl, self.width, self.height, samples)
    except RuntimeError as error:
      errors, reason = api.take_errors(self.gl), str(error)
    else:
      errors, reason = api.take_errors(self.gl), "graphics error"
      if not errors:
        return target
      target.close()
    if not samples:
      raise RuntimeError(f"No render target: {reason} {self._codes(errors)}".strip())
    self._report(f"pine: no smooth edges: {reason} {self._codes(errors)}".strip())
    return self._make_target(0)

  def _own(self, resource):
    self._closers.append(resource.close)
    return resource

  @property
  def texture(self) -> int:
    return self.target.texture

  @staticmethod
  def _shadows(scene: Scene) -> int:
    """Behind the strips in the scene's own buffer; the strips are already there."""
    corners: list[tuple] = []
    for thing in scene.things:
      if thing.shadow is None or thing.fade <= 0.01 or len(corners) == MAX_QUADS * 4:
        continue
      half_x, half_y = thing.shadow
      c, s = math.cos(thing.yaw), math.sin(thing.yaw)
      for u, v in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        px, py = v * half_x, u * half_y
        corners.append((thing.x + px * c - py * s, thing.y + px * s + py * c, 0.0, u, v, SHADOW, thing.fade))
    first = ROWS * COLUMNS * 2
    if corners:
      scene.ground[first:first + len(corners)] = corners
    return len(corners) // 4

  def draw(self, scene: Scene) -> int:
    gl = self.gl
    quads = self._shadows(scene)
    try:
      self.ground.update(scene.ground)
      projection = perspective(FIELD_OF_VIEW, self.width / self.height)
      camera = projection @ look_at(scene.eye, scene.look)
      # The horizon, straight ahead of the viewer on the ground.
      level = np.subtract(scene.look, scene.eye)[:2] / max(math.dist(scene.look[:2], scene.eye[:2]), 1e-6) * 5000
      ahead = camera @ np.array((scene.eye[0] + level[0], scene.eye[1] + level[1], 0, 1.0))
      matrix = np.ascontiguousarray(camera.T, np.float32)
      self.target.begin()
      gl.Disable(api.SCISSOR_TEST)
      gl.DepthMask(1)
      gl.ClearColor(*BACKGROUND, 1.0)
      gl.Clear(api.COLOR_BUFFER_BIT | api.DEPTH_BUFFER_BIT)
      gl.Disable(api.CULL_FACE)
      gl.Disable(api.DEPTH_TEST)
      gl.Disable(api.BLEND)
      gl.UseProgram(self.sky.id)
      gl.Uniform1f(self.sky["horizon"], float(ahead[1] / ahead[3]))
      gl.BindVertexArray(self.empty.array)
      gl.DrawArrays(api.TRIANGLES, 0, 3)

      gl.Enable(api.BLEND)
      gl.BlendFuncSeparate(api.SRC_ALPHA, api.ONE_MINUS_SRC_ALPHA, api.ONE, api.ONE_MINUS_SRC_ALPHA)
      gl.UseProgram(self.strips.id)
      gl.UniformMatrix4fv(self.strips["camera"], 1, 0, matrix.ctypes.data)
      self._ground(scene, quads)

      gl.Enable(api.DEPTH_TEST)
      gl.Enable(api.CULL_FACE)
      program = self.models
      gl.UseProgram(program.id)
      gl.UniformMatrix4fv(program["camera"], 1, 0, matrix.ctypes.data)
      gl.Uniform3f(program["eye"], *scene.eye)
      for thing in sorted(scene.things, key=lambda item: -math.dist((item.x, item.y), scene.eye[:2])):  # far to near, for the ones fading in or out
        away = math.dist((thing.x, thing.y), scene.eye[:2])
        mesh = (self.meshes.get(thing.model + "_far") if away > DETAIL else None) or self.meshes.get(thing.model)
        # Nothing may stand right in front of the viewer; the own car never does.
        fade = thing.fade if thing.model == "own" else thing.fade * min(max((away - 5.0) / 4.0, 0.0), 1.0)
        if mesh is None or fade <= 0.01:
          continue
        gl.Uniform4f(program["place"], thing.x, thing.y, thing.z, thing.scale)
        gl.Uniform2f(program["heading"], math.cos(thing.yaw), math.sin(thing.yaw))
        gl.Uniform3f(program["paint"], *(OWN_PAINT if thing.model == "own" else VEHICLE_PAINT))
        gl.Uniform1f(program["fade"], fade)
        gl.Uniform4f(program["glow"], *thing.glow)
        mesh.draw()
        self._number(program, thing)
      gl.BindVertexArray(0)
      self.target.resolve()
      if not self._checked:
        self._checked = True
        errors = api.take_errors(gl)
        if self.target.blank():
          raise RuntimeError(f"Nothing was drawn {self._codes(errors)}".strip())
        if errors:
          self._report(f"pine: graphics errors in the first picture: {self._codes(errors)}")
      return self.target.texture
    finally:
      api.restore(gl)

  def _ground(self, scene: Scene, quads: int) -> None:
    """Everything flat, from the bottom up: mapped roads, remembered ones, the road that is seen now with what is remembered of
    its paint, then its own paint, shadows and crosswalks."""
    mapped = scene.mapped
    layers = {("map", mapped.number): mapped, **{("kept", old.scene.number): old.scene for old in scene.kept}}
    self._drop_layers(keep=layers.keys())
    for name, layer in layers.items():
      if name not in self._layers and layer.triangles is not None:
        self._layers[name] = api.Mesh(self.gl, STRIP_LAYOUT, STRIP_VALUES * 4, layer.triangles.vertices, layer.triangles.indices)
    whole = 1 << 30
    if mapped.triangles is not None:
      self._layer("map", mapped, mapped.alpha, 0, mapped.triangles.over)
    for old in scene.kept:
      self._layer("kept", old.scene, old.scene.alpha, 0, old.scene.triangles.over)
      self._remembered(old, 1.0)
    surfaces = SURFACE_ROWS * (COLUMNS - 1) * 6
    self._here()
    self.ground.draw(surfaces)
    for old in scene.kept:
      self._remembered(old, old.paint)
    self._here()
    self.ground.draw((ROWS * (COLUMNS - 1) + quads) * 6 - surfaces, first=surfaces)
    if mapped.triangles is not None:
      self._layer("map", mapped, mapped.alpha, mapped.triangles.over, whole)

  def _here(self) -> None:
    self.gl.Uniform4f(self.strips["place"], 1.0, 0.0, 0.0, 0.0)
    self.gl.Uniform4f(self.strips["part"], 1.0, 0.0, 1.0, 1e3)

  def _remembered(self, old, paint: float) -> None:
    """The painted lines of a road drawn before, neighbors that are equally clear in one go, ahead of the car and behind it."""
    row, start = (COLUMNS - 1) * 6, old.scene.triangles.over
    for half, part in enumerate(((-6.0, 2.0, 1e3), (1e6, 2e6, -2.0))):
      shown, first = old.lines[:, half], 0
      for number in range(1, len(shown) + 1):
        if number == len(shown) or abs(shown[number] - shown[first]) > 0.02:
          self._layer("kept", old.scene, old.scene.alpha * paint * float(shown[first]), start + first * row, start + number * row, part)
          first = number

  def _layer(self, kind: str, layer, alpha: float, first: int, last: int, part=None) -> None:
    mesh = self._layers.get((kind, layer.number))
    if mesh is None or alpha < 0.01:
      return
    last = min(last, mesh.count)
    if last > first:
      self.gl.Uniform4f(self.strips["place"], *layer.place)
      self.gl.Uniform4f(self.strips["part"], alpha, *(part or (layer.near, layer.far, layer.back)))
      mesh.draw(last - first, first=first)

  def _drop_layers(self, keep=()) -> None:
    for name in [name for name in self._layers if name not in keep]:
      self._layers.pop(name).close()

  def _number(self, program, thing) -> None:
    """The digits on a speed-limit sign."""
    if not thing.number:
      return
    c, s = math.cos(thing.yaw), math.sin(thing.yaw)
    spacing = 0.265
    for index, character in enumerate(thing.number):
      mesh = self.meshes.get("digit_" + character)
      if mesh is None:
        continue
      offset = ((len(thing.number) - 1) / 2 - index) * spacing * thing.scale
      self.gl.Uniform4f(program["place"], thing.x - s * offset, thing.y + c * offset, thing.z, thing.scale)
      mesh.draw()

  def close(self) -> None:
    while self._closers:
      self._closers.pop()()
