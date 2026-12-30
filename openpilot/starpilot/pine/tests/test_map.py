"""The 3D view's mapped roads: reading them, finding the car on them, when they are believed, and how they are drawn."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.starpilot.navigation.road_detail import BRIDGE, CLASSES, CROSSWALK, ONE_WAY, SIGNALS, Detail, decode, encode, read_tile
from openpilot.starpilot.navigation.road_tiles import EXTENT, TileFormatError, TileKey, decode_mvt_roads, lat_lon, meters_per_tile, world_xy
from openpilot.starpilot.navigation.tests.test_road_tiles import _field, _geometry, _varint
from openpilot.starpilot.pine import badge
from openpilot.starpilot.pine.mapped import LEFT, MIDDLE, OUR_ROAD, OPPOSITE, RIGHT, SURFACE, MapLayer, build
from openpilot.starpilot.pine.scene import (DISTANCE, DOUBLE, MAPPED, OURS, PAINT, ROAD, ROW_EDGES, ROW_LANES, ROW_STOPS, WALK,
                                                                  YELLOW, Scene)
from openpilot.starpilot.pine.sense.roadmap import AGREES, CONFLICT, OFF, RoadMap, Roads, View, _clip
from openpilot.starpilot.pine.sense.worker import Eyes
from openpilot.starpilot.pine.world import World
from openpilot.starpilot.pine.tests.test_view import drive, model, named

KEY = TileKey(14, 4210, 6500)
HERE = lat_lon(KEY.x + 0.5, KEY.y + 0.5)  # the middle of a tile
SCALE = meters_per_tile(HERE[0]) / EXTENT
STREET, PRIMARY, MOTORWAY, SERVICE = (CLASSES.index(name) for name in ("street", "primary", "motorway", "service"))


# A tile as Mapbox sends it

def value(item):
  if isinstance(item, str):
    return _field(1, 2, item.encode())
  return _field(6, 0, (item << 1) ^ (item >> 63))


def tile(features):
  """(tags, kind, lines) as a vector tile with a road layer."""
  keys = sorted({key for tags, *_ in features for key in tags})
  values = []
  body = _field(15, 0, 2) + _field(1, 2, b"road")
  for tags, kind, lines in features:
    packed = b""
    for key, item in tags.items():
      if item not in values:
        values.append(item)
      packed += _varint(keys.index(key)) + _varint(values.index(item))
    if kind == 1:
      geometry, x, y = _varint(1 | len(lines) << 3), 0, 0
      for px, py in lines:
        geometry += b"".join(_varint((step << 1) ^ (step >> 31)) for step in (px - x, py - y))
        x, y = px, py
    else:
      geometry = _geometry(lines)
    body += _field(2, 2, _field(2, 2, packed) + _field(3, 0, kind) + _field(4, 2, geometry))
  for key in keys:
    body += _field(3, 2, key.encode())
  for item in values:
    body += _field(4, 2, value(item))
  return _field(3, 2, body + _field(5, 0, EXTENT))


def test_a_tile_gives_the_overlay_its_lines_and_the_view_the_rest():
  data = tile([({"class": "motorway", "oneway": "true", "ref": "I 15", "structure": "none"}, 2, [[(0, 0), (300, 0)]]),
               ({"class": "secondary", "oneway": "false", "name": "Main Ave", "structure": "bridge", "layer": 1}, 2, [[(100, -90), (100, 90)]]),
               ({"class": "path", "type": "crossing"}, 2, [[(10, 10), (30, 10)]]),
               ({"class": "path", "type": "footway"}, 2, [[(1, 1), (2, 2)]]),
               ({"class": "traffic_signals"}, 1, [(50, 60), (70, 65)]),
               ({"class": "motorway_link", "oneway": "true", "structure": "tunnel", "layer": -1}, 2, [[(0, 5), (9, 9)]])])
  drawn, detail = read_tile(data)
  before = decode_mvt_roads(data)
  assert drawn.keys() == before.keys() and all((a == b).all() for kind in drawn for a, b in zip(drawn[kind], before[kind], strict=True))
  for one in (detail, decode(encode(detail, 20_800))):
    (highway, street, walk, ramp) = one.lines()
    assert highway[1:] == (MOTORWAY, ONE_WAY, 0, "I 15") and highway[0].tolist() == [[0, 0], [300, 0]]
    assert street[2:] == (2, 1, "Main Ave") and walk[1] == CROSSWALK and ramp[2:4] == (ONE_WAY | 4, -1)
    assert one.spots.tolist() == [[SIGNALS, 50, 60], [SIGNALS, 70, 65]]
  raw = encode(detail, 20_800)
  assert decode(raw).day == 20_800
  empty = decode(encode(read_tile(b"")[1], 1))
  assert not len(empty.ends) and not len(empty.spots)
  for bad in (b"", raw[:-14], b"XXXX" + raw[4:], raw[:30] + bytes([raw[30] ^ 255]) + raw[31:]):
    with pytest.raises(TileFormatError):
      decode(bad)


# A small town, in meters east and north of the middle of the tile

def town(*roads, signals=()):
  """Roads as (class, one-way, name, points), stored like a downloaded tile."""
  points, ends, kinds, flags, names = [], [], [], [], []
  for kind, one_way, name, line in roads:
    points += [(EXTENT / 2 + x / SCALE, EXTENT / 2 - y / SCALE) for x, y in line]
    ends.append(len(points))
    kinds.append(kind)
    flags.append(ONE_WAY * one_way)
    names.append(name)
  spots = [(SIGNALS, round(EXTENT / 2 + x / SCALE), round(EXTENT / 2 - y / SCALE)) for x, y in signals]
  return Detail(np.rint(np.array(points)).astype(np.int32), np.array(ends, np.int32), np.array(kinds, np.uint8), np.array(flags, np.uint8),
                np.zeros(len(ends), np.int8), names, np.array(spots, np.int32).reshape(-1, 3))


HIGHWAY = town((PRIMARY, True, "72", [(-900, 0), (0, 0)]), (PRIMARY, True, "72", [(0, 0), (900, 0)]),  # ours, in two pieces
               (PRIMARY, True, "72", [(900, 24), (-900, 24)]),  # the other side
               (STREET, False, "Oak St", [(100, -400), (100, 400)]),  # across both
               (STREET, False, "Elm St", [(200, -300), (200, 0)]),  # joins from the right
               (SERVICE, False, "", [(40, -300), (40, -12)]), signals=[(94, 6), (106, 18)])
TWO_WAY = town((CLASSES.index("tertiary"), False, "Main St", [(-900, 0), (900, 0)]), (STREET, False, "Oak St", [(100, -400), (100, 400)]))


def roads(place, detail=HIGHWAY):
  return Roads({KEY: detail}, HERE, np.array(place, float), 1)


def drawn(detail, place=(0.0, -1.8), name="Main St"):
  """The parts of each road that are drawn for a car on ``name``, as (flags, lowest x, lowest y, highest x, highest y)."""
  found = roads(place, detail)
  own = next(number for number, chain in enumerate(found.chains) if chain.name == name)
  chain, parts = found.chains[own], []
  for road in found.drawing(own, float(np.interp(place[0], chain.points[:, 0], chain.along)), 1, 6.0, 2)["roads"]:
    points = np.array(road["p"]).reshape(-1, 2)[[int(item, 16) & SURFACE > 0 for item in road["m"]]] / 10
    parts.append((road["f"], *points.min(axis=0).tolist(), *points.max(axis=0).tolist()))
  return sorted(parts, key=lambda part: part[1])


def test_only_what_belongs_to_the_road_ahead_is_drawn():
  tertiary = CLASSES.index("tertiary")
  main = (tertiary, False, "Main St", [(-900, 0), (900, 0)])
  assert len(drawn(town(main, (STREET, False, "Behind", [(-300, 80), (300, 80)]), (SERVICE, False, "", [(-100, -40), (100, -40)])))) == 1
  ours, across, joins, drive = drawn(town(main, (STREET, False, "Oak St", [(-60, -300), (-60, 300)]), (STREET, False, "Elm St", [(40, 0), (40, 300)]),
                                          (SERVICE, False, "", [(90, 0), (90, -40), (160, -40)])))
  assert -85 < across[2] < -65 and 65 < across[4] < 85 and joins[2] == 0 and 65 < joins[4] < 85  # not all the way behind the houses
  assert -30 < drive[2] < -12 and drive[4] == 0  # the driveway's mouth, not the parking lot
  frontage = drawn(town(main, (STREET, False, "Frontage Rd", [(-300, 20), (300, 20)])))
  assert len(frontage) == 2 and frontage[1][3] > 150


@pytest.mark.parametrize("half", (60, 12))
def test_what_passes_over_us_is_not_drawn_on_our_road(half):
  detail = town((PRIMARY, False, "Main St", [(-900, 0), (900, 0)]), (PRIMARY, False, "High St", [(100, -400), (100, -half)]),
                (PRIMARY, False, "High St", [(100, -half), (100, half)]), (PRIMARY, False, "High St", [(100, half), (100, 400)]))
  assert len(drawn(detail)) == 2
  detail.flags[2] |= BRIDGE  # in two points, and without a level
  assert len(drawn(detail)) == 1


def test_what_was_learned_beside_one_road_does_not_shift_the_next_one_along():
  town_map = drive_map()[0]
  town_map.bias = np.array((0.0, 6.0))
  town_map.heading = math.pi / 2  # turned off to the left: what was beside us is ahead now
  for _ in range(40):
    town_map.update(View(edges=(5.5, -5.5), road=True), 0.2)
  assert abs(town_map.bias[1]) < 1


def test_pieces_of_a_road_become_one_and_tiles_do_not_repeat_each_other():
  town_map = roads((0, 0))
  ours = [chain for chain in town_map.chains if chain.name == "72" and chain.points[0, 0] < chain.points[-1, 0]]
  assert len(ours) == 1 and ours[0].along[-1] == pytest.approx(350, abs=1)  # one road, as far as the piece reaches
  parts = _clip(np.array([(-5.0, 5.0), (5.0, 5.0), (5.0, 15.0), (7.0, 15.0), (7.0, 5.0)]), 0.0, 10.0)
  assert [part.tolist() for part in parts] == [[[0, 5], [5, 5], [5, 10]], [[7, 10], [7, 5]]]


def test_a_junction_has_no_lines_across_it_and_the_other_side_is_known():
  town_map = roads((60, 0))
  own = next(number for number, chain in enumerate(town_map.chains) if chain.name == "72" and chain.ways[0][0] > 0)
  start = float(np.interp(60, town_map.chains[own].points[:, 0], town_map.chains[own].along))
  drawing = town_map.drawing(own, start, 1, 5.5, 3)
  ours, = (road for road in drawing["roads"] if road["f"] & OUR_ROAD)
  other, = (road for road in drawing["roads"] if road["f"] & OPPOSITE)
  assert set(other["n"]) == {3} and max(other["w"]) == 55
  points, there = np.array(ours["p"]).reshape(-1, 2) / 10, np.array([int(item, 16) for item in ours["m"]])

  def at(x):
    return there[abs(points[:, 0] - x).argmin()]
  assert at(60) == SURFACE | LEFT | MIDDLE | RIGHT
  assert at(100) == SURFACE  # Oak Street crosses
  assert at(200) & (LEFT | RIGHT) == LEFT  # Elm Street joins on the right
  assert at(40) & RIGHT  # a driveway is no junction
  (x, y, way), = drawing["lights"]  # one for the whole junction, at our right
  assert 88 < x < 100 and -8 < y < -5 and way == 0


# How many lanes

def counts(*roads):
  """(class, one-way, lanes, start, end) in meters, as ``StateRoads.counted`` gives them."""
  scale, (ax, ay) = meters_per_tile(HERE[0]), world_xy(*HERE)
  ends = [np.array([(ax + roads[row][at][0] / scale, ay - roads[row][at][1] / scale) for row in range(len(roads))]) for at in (3, 4)]
  return (*ends, np.array([road[2] for road in roads]), np.array([road[0] for road in roads]), np.array([road[1] for road in roads]))


def test_lanes_are_drawn_where_they_are_counted():
  counted = counts((PRIMARY, True, 2, (-900, 1), (90, 1)), (PRIMARY, True, 4, (90, 1), (900, 1)), (PRIMARY, True, 3, (900, 25), (-900, 25)),
                   (STREET, False, 5, (101, -400), (101, 400)), (STREET, False, 7, (-50, -3), (-40, -3)))
  town_map = Roads({KEY: HIGHWAY}, HERE, np.array((0.0, 0.0)), 1, counted)
  own = next(number for number, chain in enumerate(town_map.chains) if chain.name == "72" and chain.ways[0][0] > 0)
  start = float(np.interp(0, town_map.chains[own].points[:, 0], town_map.chains[own].along))
  assert town_map.chains[own].half[0] == pytest.approx(2 * 1.8 + 0.4) and town_map.chains[own].half[-1] == pytest.approx(4 * 1.8 + 0.4)

  def road(drawing, chosen):
    return next(road for road in drawing["roads"] if chosen(road))
  drawing = town_map.drawing(own, start, 1, 5.0, 2)
  ours = road(drawing, lambda one: one["f"] & OUR_ROAD)
  points = np.array(ours["p"]).reshape(-1, 2) / 10
  assert set(ours["n"]) == {2, 4} and [ours["n"][abs(points[:, 0] - x).argmin()] for x in (-50, 70, 110, 160)] == [2, 2, 4, 4]
  assert ours["w"][abs(points[:, 0] + 50).argmin()] == 50 and ours["w"][abs(points[:, 0] - 160).argmin()] == 86  # as seen, and two lanes more
  assert set(road(drawing, lambda one: one["f"] & OPPOSITE)["n"]) == {3}
  cross = road(drawing, lambda one: set(one["n"]) == {5})
  assert max(cross["w"]) == round(10 * (5 * 1.8 + 0.4))
  # The cameras are right about the road here; farther on the map says.
  assert set(road(town_map.drawing(own, start, 1, 5.0, 3), lambda one: one["f"] & OUR_ROAD)["n"]) == {3, 4}
  # A turn lane between yellow lines that are broken on the inside, and two lanes on each side.
  kinds = build({"roads": [cross], "walks": []}).vertices
  yellow = kinds[(kinds[:, 5].astype(int) & (PAINT | YELLOW | DOUBLE)) == PAINT | YELLOW | DOUBLE]
  assert {int(kind) & 3 for kind in yellow[:, 5]} == {1, 2}
  white = kinds[(kinds[:, 5].astype(int) & (PAINT | YELLOW)) == PAINT]
  middle = np.array(cross["p"]).reshape(-1, 2)[:, 0].mean() / 10
  assert set(np.round(abs(white[:, 0] - middle), 0)) == {5.0, 6.0}  # 5.4 m, with half a line's width


def test_a_state_map_gives_way_to_mapbox_when_that_arrives():
  first, second = town((PRIMARY, True, "72", [(-900, 0), (900, 0)])), town((PRIMARY, True, "72", [(-900, 0), (900, 0)]))
  second.day = 20_800
  given = [first]
  found = RoadMap(lambda key: given[-1] if key == KEY else None)
  assert found._tile(KEY) is first
  given.append(second)
  assert found._tile(KEY) is first
  found.clock += 21
  assert found._tile(KEY) is second
  given.append(None)
  found.clock += 100
  assert found._tile(KEY) is second


# The car on it

def drive_map(detail=HIGHWAY, *, seconds=6.0, start=-60.0, speed=15.0, lane=-1.8, gps=(2.0, -3.0), bend=0.0, turn=0.0, edges=5.5, yellow=None, way=1):
  """East along the highway, ``lane`` meters left of the road's line, with a GPS that is off by ``gps``."""
  found, noise = RoadMap(lambda key: detail if key == KEY else None), np.random.default_rng(1)
  scale, (ax, ay) = meters_per_tile(HERE[0]), world_xy(*HERE)
  x = start
  for step in range(round(seconds / 0.05)):
    x += way * speed * 0.05
    found.move(speed, 0.0, 0.05)
    if step % 2 == 0:
      east, north = np.array((x, way * lane)) + gps + noise.normal(0, 0.4, 2)
      found.fix(step + 1, *lat_lon(ax + east / scale, ay - north / scale), 90.0 * (1 if way > 0 else 3))
    if step % 4 == 0:
      ahead = np.arange(0.0, 90.0, 5.0)
      found.update(View(None if yellow is None else -lane + yellow, (-lane + edges, -lane - edges), turn, ahead, -lane + bend * ahead ** 2 / 2 + turn * ahead,
                        True, 3), 0.2)
  east, north, heading = found.pose()
  ox, oy = world_xy(*found.anchor)
  return found, (east + (ox - ax) * scale - x, north + (ay - oy) * scale - way * lane), heading


def lose(found, seconds, speed=15.0, fix=None):
  """Drive on without the usual GPS; ``fix(step)`` may give another one: meters it is off to the east and north, and how exact it says it is."""
  scale, (ax, ay) = meters_per_tile(HERE[0]), world_xy(*HERE)
  states, x = [], 30.0
  for step in range(round(seconds / 0.05)):
    x += speed * 0.05
    found.move(speed, 0.0, 0.05)
    if fix is not None and step % 20 == 0:
      east, north, accuracy = fix(step)
      found.fix(10_000 + step, *lat_lon(ax + (x + east) / scale, ay - (-1.8 + north) / scale), 90.0, 0.0, accuracy)
    if step % 4 == 0:
      ahead = np.arange(0.0, 90.0, 5.0)
      found.update(View(None, (7.3, -3.7), 0.0, ahead, 1.8 + 0 * ahead, True, 3), 0.2)
    states.append(found.state)
  return states, x


def off_by(found, x):
  return found.pose()[0] + (world_xy(*found.anchor)[0] - world_xy(*HERE)[0]) * meters_per_tile(HERE[0]) - x


def test_without_gps_the_map_goes_on_for_a_moment_and_then_stops_instead_of_guessing():
  found, _, _ = drive_map()
  states, _ = lose(found, 12.0)
  assert states[60] == AGREES and states[-1] == OFF


def test_a_rough_or_wrong_fix_does_not_drag_the_roads_along():
  # When the comma's own GPS is lost the phone takes over, and it may be far off.
  found, _, _ = drive_map()
  _, x = lose(found, 4.0, fix=lambda step: (28.0, 6.0, 24.0))
  assert abs(off_by(found, x)) < 6.0
  found, _, _ = drive_map()
  _, x = lose(found, 1.5, fix=lambda step: (70.0, 0.0, 3.0))  # one place now, another in a second: a reflection
  assert abs(off_by(found, x)) < 6.0
  found, _, _ = drive_map()
  states, x = lose(found, 8.0, fix=lambda step: (70.0, 0.0, 3.0))  # and what stays true is believed
  assert abs(off_by(found, x) - 70.0) < 4.0 and states[-1] == AGREES


def test_the_direction_is_known_before_the_car_is_fast():
  found, _, _ = drive_map(speed=2.5, seconds=14.0)
  assert found.state == AGREES


def test_the_map_is_moved_to_where_the_cameras_see_the_road():
  found, (along, aside), heading = drive_map()
  assert found.state == AGREES and abs(aside) < 0.3 and abs(along) < 3 and abs(heading) < 0.02
  report = found.report()
  assert report["state"] == "green" and report["map"]["id"] == report["id"] and "map" not in found.report()  # sent once
  # What is known about places around the car, for the vehicles seen there: our side, the other side, the street across.
  assert found.way(20, 1.8) == (pytest.approx(0, abs=0.03), 1) and found.way(30, 25.8)[1] == -1
  across, flow = found.way(100 - 30 - 0.0, -28)
  assert abs(across) == pytest.approx(math.pi / 2, abs=0.05) and flow in (-1, 0, 1)
  assert found.way(20, 14) is None


def test_two_way_roads_are_matched_by_their_yellow_line():
  found, (_, aside), _ = drive_map(TWO_WAY, yellow=0.0, gps=(1.0, 2.5))
  assert found.state == AGREES and abs(aside) < 0.3
  assert found.way(25, 4.2)[1] == -1 and found.way(25, -0.5)[1] == 1
  back, (_, aside), _ = drive_map(TWO_WAY, yellow=0.0, start=60, way=-1)
  assert back.state == AGREES and abs(aside) < 0.3 and back.way(25, 4.2)[1] == -1


@pytest.mark.parametrize("wrong", [{"bend": 1 / 120}, {"turn": 0.5}, {"gps": (0.0, -70.0)}, {"gps": (0.0, -16.0)}])
def test_a_map_that_does_not_fit_is_not_used(wrong):
  found, *_ = drive_map(**wrong)
  assert found.state == CONFLICT and found.why and "map" not in found.report() and found.way(20, 0) is None


def test_the_other_side_of_the_highway_is_not_ours():
  # Off by most of the median, against the traffic of the road that is nearest.
  found, *_ = drive_map(gps=(0.0, 20.0))
  assert found.state != AGREES


def test_without_map_or_gps_it_is_red():
  found, *_ = drive_map(None)
  assert found.state == OFF and "download" in found.why
  assert RoadMap(lambda key: None).report() == {"state": "red", "why": "no position yet"}
  found, *_ = drive_map()
  for _ in range(100):
    found.move(15.0, 0.0, 0.1)
  found.update(View(), 0.2)
  assert found.state == OFF


def test_a_changed_mind_takes_a_moment():
  found, *_ = drive_map(seconds=5)
  wrong = View(None, (7.3, -3.7), 0.0, np.arange(0, 90.0, 5), np.arange(0, 90.0, 5) ** 2 / 200, True, 3)
  found.update(wrong, 0.2)
  assert found.state == AGREES  # one odd look
  for _ in range(5):
    found.update(wrong, 0.2)
  assert found.state == CONFLICT


# On the screen

def shown(seconds=5.0, **values):
  found, *_ = drive_map(seconds=seconds, **values)
  return found.report()


def view_with(report, seconds=2.0, **values):
  world = World()
  for step in range(round(seconds / 0.05)):
    sense = {"map": report} if step % 4 == 0 else None
    drive(world, 0.05, speed=0.0, model=model(**values), sense=sense)
  return world


def test_a_piece_of_map_is_built_once_and_moved_with_the_car():
  world, report = World(), shown()
  drive(world, 0.05, speed=15.0, sense={"map": report})
  number = world.scene.mapped.number
  for _ in range(30):
    drive(world, 0.05, speed=15.0)
  mapped = world.scene.mapped
  assert mapped.number == number and mapped.alpha > 0.8
  c, s, x, y = mapped.place
  triangles = mapped.triangles
  kinds = triangles.vertices[:, 5].astype(int)
  assert len(triangles.vertices) < 65_536 and triangles.indices.max() < len(triangles.vertices)
  ours = triangles.vertices[(kinds == ROAD | MAPPED | OURS)][:, :2]
  left = s * ours[:, 0] + c * ours[:, 1] + y
  assert abs(left.max() + left.min()) / 2 == pytest.approx(1.8, abs=0.4)  # the middle of the road is left of the car


def test_yellow_lines_crosswalks_and_our_own_road_are_told_apart():
  drawing = {"id": 1, "lights": [], "walks": [[0.0, 0.0, 10.0, 0.0]], "roads": [
    {"f": 0, "n": 0, "p": [0, 0, 0, 500, 0, 1000], "w": [46, 46, 46], "m": "f8f"},
    {"f": OUR_ROAD, "n": 0, "p": [0, 0, 500, 0], "w": [40, 40], "m": "ff"}]}
  triangles = build(drawing)
  kinds = triangles.vertices[:, 5].astype(int)
  assert set(kinds) >= {ROAD | MAPPED, ROAD | MAPPED | OURS, PAINT | DOUBLE | YELLOW | MAPPED, WALK | MAPPED}
  assert set(kinds[triangles.indices[triangles.over:]]) == {WALK | MAPPED}
  yellow = triangles.vertices[kinds == PAINT | DOUBLE | YELLOW | MAPPED]
  assert yellow[2, 6] == 0 and yellow[0, 6] == 1  # not across the junction
  assert build({"id": 2, "roads": [], "walks": [], "lights": []}) is None


def test_our_edges_open_where_a_street_joins_and_the_rest_of_the_road_comes_from_the_map():
  report = shown(seconds=8.0)  # 40 m before Oak Street
  east = 60.0 - 100.0
  world = view_with(report, speed=6.0)
  strips = world.scene.strips
  at = abs(DISTANCE + east).argmin()
  edges, lanes = strips[ROW_EDGES][..., 6], strips[ROW_LANES][..., 6]
  assert edges[:, at].max() < 0.2 and lanes[:, at].max() < 0.2 and edges[:, abs(DISTANCE - 15).argmin()].min() > 0.4
  mapped = world.scene.mapped
  assert 50 < mapped.near < 70 and mapped.far > mapped.near
  alone = view_with({"state": "yellow", "why": "x"}, speed=6.0)
  assert alone.scene.mapped.alpha == 0 and alone.scene.strips[ROW_EDGES][:, at, :, 6].min() > 0.4
  assert (strips[ROW_STOPS][..., 6] == 0).all()


def test_a_car_on_a_mapped_street_is_drawn_along_it():
  report = shown(seconds=8.0)  # 40 m before Oak Street
  world = view_with(report, speed=6.0)
  c, s, x, y = world.scene.mapped.place
  streets = world.mapped.streets()
  first = np.array(report["map"]["roads"][0]["p"][:2]) / 10  # the same place as the drawn one
  assert streets.starts[0] == pytest.approx((c * first[0] - s * first[1] + x, s * first[0] + c * first[1] + y), abs=0.01)
  things = [{"id": 5, "kind": "car", "x": 40.0, "y": 25.0, "z": 0.0, "yaw": math.pi / 2 + 0.4, "vx": 0.0, "vy": 0.0, "moving": False, "lamp": ""}]
  for _ in range(20):
    drive(world, 0.05, speed=0.0, model=model(), sense={"map": report, "lines": [], "things": things})
  car = world.seen.known[5]  # where the street crosses the other side of the highway
  assert abs(car.yaw - math.pi / 2) < 0.1 and abs(car.y - 25.0) < 0.5 and car.fade > 0.9


def test_mapped_lights_are_dark_and_give_way_to_seen_ones():
  report = shown(seconds=6.0)
  world = view_with(report)
  light, = named(world.scene, "traffic_light")
  assert light.glow == (0, 0, 0, 0) and 50 < light.x < 80 and light.y < -2
  seen = {"id": 3, "kind": "light", "x": light.x + 8, "y": 1.0, "z": 5.0, "yaw": 0.0, "vx": 0.0, "vy": 0.0, "moving": False, "lamp": "red", "sure": 1.0}
  for _ in range(20):
    drive(world, 0.05, speed=0.0, model=model(), sense={"map": report, "lines": [], "things": [seen]})
  assert sum(thing.model in ("traffic_light", "hanging_light") for thing in world.scene.things) == 1


def test_without_reports_the_map_fades():
  layer = MapLayer()
  layer.report(shown(), 0.0, 0.0, 0.0)
  for _ in range(36):
    layer.advance(0.0, 0.0, 0.05)
  assert layer.state == "green" and layer.fade > 0.9
  for _ in range(80):
    layer.advance(0.0, 0.0, 0.05)
  assert layer.state == "red" and layer.scene.alpha == 0


def test_the_sign_keeps_clear_of_other_things_and_shows_its_color():
  x, y = badge.place((1920, 1080))
  assert x > 1700 and 850 < y < 930
  assert badge.place((1920, 1080), [(1700, 800, 220, 200)])[1] < 800 - badge.SIZE
  assert Scene().mapped.alpha == 0 and set(badge.COLORS) == {"red", "yellow", "green", "gray"}
  written, shapes = [], []

  class Screen:
    def __getattr__(self, name):
      return (lambda *args: args) if name[0].isupper() else lambda *args: shapes.append((name, args))
  fonts = SimpleNamespace(measure=lambda text, role, size: SimpleNamespace(width=9 * len(text), height=size),
                          draw=lambda text, role, size, x, y, color: written.append((text, x, y)))
  sign = badge.MapBadge(Screen(), fonts, SimpleNamespace(NORMAL=0))
  sign.draw((1920, 1080), "green", why="ignored")
  sign.draw((1920, 1080), "red", why="no Mapbox key")
  assert [text for text, *_ in written] == [badge.CREDIT, "No Mapbox key"] and all(x > 0 and y < 1000 for _, x, y in written)
  colors = {args[-1] for name, args in shapes if name == "draw_rectangle_rounded_lines_ex"}
  assert colors == {(*badge.COLORS["green"], 190), (*badge.COLORS["red"], 190)}
  written.clear()
  sign.draw_jetlink((1920, 1080), "Open Jetlink on the iPad/iPhone and keep it open", True)
  sign.draw((1920, 1080), "red", why="no Mapbox key")
  (jetlink, x, upper), (_, _, lower) = written
  assert jetlink.startswith("Jetlink: Open") and x > 0 and upper + badge.TEXT_SIZE <= lower  # one above the other


def test_the_reader_says_why_there_is_no_map(tmp_path, monkeypatch):
  from openpilot.starpilot.navigation import offline_roads
  from openpilot.starpilot.pine.sense.worker import stored_roads
  monkeypatch.setattr(offline_roads, "roads_root", lambda: tmp_path)
  state = offline_roads.OfflineState(tmp_path)

  def why(**status):
    state.write_status({"hasKey": True, "failure": None, "network": "wifi", **status})
    found = stored_roads()
    for step in range(1, 4):
      found.move(15.0, 0.0, 0.1)
      found.fix(step, *HERE, 90.0)
    found.update(View(road=True), 0.2)
    assert found.state == OFF
    return found.why
  assert why(hasKey=False) == "no Mapbox key" and why(failure="budget") == "free map data used up"
  assert why(network="offline") == "no map here and offline" and why() == "no map downloaded here"
  store = offline_roads.TileStore(tmp_path, min_free_bytes=0)
  for detail in (b"damaged", encode(HIGHWAY, 1)):
    store.write_detail("driven", KEY, detail)
    assert (stored_roads()._load(KEY) is None) == (detail == b"damaged")


def test_the_reader_describes_our_road_from_what_it_sees():
  eyes = Eyes(None)
  x = 192.0 * (np.arange(33) / 32.0) ** 2
  lines = np.stack([np.full(33, side) for side in (5.4, 1.8, -1.8, -5.4)])
  sure = np.array([0.8, 0.9, 0.9, 0.2])
  eyes.model(lines, sure, np.stack([np.full(33, 6.0), np.full(33, -9.0)]), np.array([0.3, 0.4]), np.linspace(0, 100, 33), np.zeros(33))
  view = eyes._our_road()
  assert view.edges == (6.0, -9.0) and view.lanes == 2 and view.road and not view.turning and abs(view.heading) < 0.01
  assert view.path_x[-1] <= 95 and len(x) == 33
  eyes.model(lines, sure, lines[:2], np.array([0.3, 2.0]), np.linspace(0, 40, 33), -np.linspace(0, 25, 33))
  assert eyes._our_road().turning and eyes._our_road().edges[1] is None


def test_behind_us_the_map_shows_the_road_until_we_have_driven_it():
  world = view_with(shown())
  assert world.scene.mapped.back < 10  # just opened: only a little of the road behind is known
  for step in range(200):
    drive(world, 0.05, speed=15.0, sense={"map": shown()} if step % 4 == 0 else None)
  assert world.scene.mapped.back > 60
