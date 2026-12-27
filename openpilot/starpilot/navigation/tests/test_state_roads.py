"""Lane counts and roads from the state maps: mapd's own files, the ready cells, archives, and which cells are kept."""
import io
import math
from pathlib import Path
import tarfile

import capnp
import numpy as np
import pytest

from openpilot.starpilot.navigation import state_roads
from openpilot.starpilot.navigation.road_detail import CLASSES, ONE_WAY
from openpilot.starpilot.navigation.road_tiles import DATA_ZOOM, EXTENT, TileFormatError, TileKey, world_xy
from openpilot.starpilot.navigation.state_roads import (StateRoads, StateRoadsKeeper, cell_of, cell_path, cells_near, decode, encode, group_of, read_mapd,
                                                        state_bounds, tile_count)

HERE = 36.1147, -115.1728  # the Las Vegas Strip
REPO = Path(__file__).resolve().parents[4]


@pytest.fixture(scope="session")
def mapd(tmp_path_factory):
  """mapd's own description of its files. Only Go's annotations, which it imports, are made up here."""
  folder = tmp_path_factory.mktemp("schema")
  (folder / "go.capnp").write_text("@0xd12a1c51fedd6c88;\nannotation package(file) :Text;\nannotation import(file) :Text;\n")
  capnp.remove_import_hook()
  text = (REPO / "mapd_repo/cereal/offline/offline.capnp").read_text().replace("@0xda3a0d9284ca402f", "@0xda3a0d9284ca4030")
  (folder / "offline.capnp").write_text(text)
  return capnp.load(str(folder / "offline.capnp"), imports=[str(folder)])


def written(mapd, *ways):
  """(id, class, one-way, lanes, name, ref, [(lat, lon)]) as mapd's generator writes them."""
  message = mapd.Offline.new_message()
  rows = message.init("ways", len(ways))
  for row, (number, kind, one_way, lanes, name, ref, line) in zip(rows, ways, strict=True):
    row.id, row.highwayClass, row.oneWay, row.lanes, row.name, row.ref = number, kind, one_way, lanes, name, ref
    nodes = row.init("nodes", len(line))
    for node, (lat, lon) in zip(nodes, line, strict=True):
      node.latitude, node.longitude = lat, lon
  return message.to_bytes_packed()


def off(east, north):
  return HERE[0] + north / 111_320, HERE[1] + east / (111_320 * math.cos(math.radians(HERE[0])))


@pytest.fixture
def city(mapd):
  return written(mapd, (1, "motorway", True, 3, "", "I 15", [off(-800, 0), off(0, 0), off(800, 0)]),
                 (2, "secondary", False, 5, "Main St", "", [off(300, -60), off(300, 60)]),  # over the highway
                 (3, "secondary", False, 5, "Main St", "", [off(300, 60), off(300, 900)]),
                 (4, "residential", False, 0, "Oak St", "", [off(300, 400), off(700, 400)]),
                 (5, "unclassified", False, 2, "Elm St", "", [off(700, 400), off(700, 900)]))


def test_mapds_files_are_read_and_kept_small(city):
  cell = read_mapd(city)
  for one in (cell, decode(encode(cell))):
    assert one.lanes.tolist() == [3, 5, 5, 0, 2] and list(one.names)[:2] == ["I 15", "Main St"] and one.ids.tolist() == [1, 2, 3, 4, 5]
    assert one.kinds.tolist() == [CLASSES.index(name) for name in ("motorway", "secondary", "secondary", "street", "street")]
    assert one.flags.tolist() == [ONE_WAY, 0, 0, 0, 0] and np.allclose(one.places[1], HERE, atol=1e-7)
  raw = encode(cell)
  for bad in (b"", raw[:-9], raw[:20] + bytes([raw[20] ^ 255]) + raw[21:]):
    with pytest.raises(TileFormatError):
      decode(bad)
  with pytest.raises(TileFormatError):
    read_mapd(b"\x10\x05nonsense")


def test_cells_are_named_as_mapd_names_them():
  assert cell_of(*HERE) == (144, -461) and group_of((144, -461)) == (36, -116)
  assert cell_path((144, -461)) == "36/-116/36.000000_-115.250000_36.250000_-115.000000"
  assert group_of(cell_of(-33.9, 151.2)) == (-34, 150)
  near = cells_near(*HERE, 9000.0)
  assert near[0] == (144, -461) and (144, -462) in near


def ready(root, data):
  folder = root / "osm/ready"
  folder.mkdir(parents=True)
  for cell in cells_near(*HERE, 30_000):
    (folder / f"{cell[0]}_{cell[1]}.ln").write_bytes(encode(read_mapd(data)))
  return StateRoads(root)


def test_a_tile_without_mapbox_has_its_roads_and_bridges(tmp_path, city):
  x, y = world_xy(*HERE)
  roads = ready(tmp_path, city)
  detail = roads.tile(TileKey(DATA_ZOOM, int(x), int(y)))
  lines = {name + str(level): points for points, _, _, level, name in detail.lines()}
  assert "I 150" in lines and "Main St1" in lines  # the street over the highway is a bridge
  middle = np.array(((x - int(x)) * EXTENT, (y - int(y)) * EXTENT))
  assert np.hypot(*(lines["I 150"][1] - middle)) < 2 and detail.day == 0
  assert roads.tile(TileKey(DATA_ZOOM, int(x) + 200, int(y))) is None  # not ready is not the same as empty


def test_lanes_come_once_from_roads_somebody_has_counted(tmp_path, city):
  first, last, lanes, kinds, one_way = ready(tmp_path, city).counted(*HERE, 500.0)
  assert sorted(lanes.tolist()) == [3, 3, 5, 5] and one_way.sum() == 2 and len(first) == len(last) == len(kinds) == 4
  assert StateRoads(tmp_path / "none").counted(*HERE, 500.0) is None


# Getting them

class Server:
  def __init__(self, data=b"", status=200, length=None):
    self.data, self.status_code, self.asked = data, status, []
    self.headers = {"Content-Length": str(len(data) if length is None else length)}

  def get(self, url, **_):
    self.asked.append(url)
    return self

  def __enter__(self):
    return self

  def __exit__(self, *_):
    pass

  def iter_content(self, size):
    for at in range(0, len(self.data), size):
      yield self.data[at:at + size]


def archive(files):
  out = io.BytesIO()
  with tarfile.open(fileobj=out, mode="w:gz") as packed:
    for name, data in files.items():
      info = tarfile.TarInfo(name)
      info.size = len(data)
      packed.addfile(info, io.BytesIO(data))
  return out.getvalue()


def run(keeper, network="cellular", times=30, **kw):
  for _ in range(times):
    keeper.step(HERE, network, wanted=True, **{"onroad": True, **kw})
    if keeper._thread is not None:
      keeper._thread.join(10)


def test_a_new_area_is_fetched_once_over_lte(tmp_path, city):
  cells = {f"offline/{cell_path(cell)}": city for cell in cells_near(*HERE, 30_000) if group_of(cell) == (36, -116)}
  server = Server(archive({**cells, "offline/36/-116/../../../evil": b"x", "offline/40/-74/40.000000_-74.000000_40.250000_-73.750000": b"x"}))
  keeper = StateRoadsKeeper(tmp_path, session=server)
  run(keeper)
  assert server.asked == ["https://map-data.pfeifer.dev/offline/36/-116.tar.gz"] and keeper.failure is None
  assert StateRoads(tmp_path).counted(*HERE, 500.0) is not None
  assert not list(tmp_path.rglob("evil")) and not (tmp_path / "osm/40").exists() and not list(tmp_path.rglob(".fetch-*"))


@pytest.mark.parametrize("server, network, asked", [(Server(status=404), "cellular", 1), (Server(b"broken"), "wifi", 1), (Server(length=1 << 29), "wifi", 1),
                                                    (Server(b"x"), "offline", 0)])
def test_a_failed_archive_is_not_asked_for_again_at_once(tmp_path, server, network, asked):
  keeper = StateRoadsKeeper(tmp_path, session=server)
  run(keeper, network)
  assert len(server.asked) == asked and StateRoads(tmp_path).counted(*HERE, 500.0) is None
  keeper.step(HERE, network, wanted=False)
  assert len(server.asked) == asked


def test_a_downloaded_state_needs_no_archive(tmp_path, city):
  offline, name = tmp_path / "offline", "a" * 64
  for cell in cells_near(*HERE, 30_000):
    path = offline / "generations" / name / cell_path(cell)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(city)
  (offline / "current.json").write_text(f'{{"version":1,"generation":"{name}"}}')
  server = Server()
  run(StateRoadsKeeper(tmp_path / "roads", offline, server))
  assert not server.asked and StateRoads(tmp_path / "roads").counted(*HERE, 500.0) is not None


def test_what_is_fetched_does_not_grow_without_end(tmp_path, monkeypatch, city):
  keeper = StateRoadsKeeper(tmp_path)
  for lat, lon in ((36, -116), (40, -74)):
    folder = tmp_path / f"osm/{lat}/{lon}"
    folder.mkdir(parents=True)
    (folder / ".complete").write_bytes(b"1")
    (folder / "data").write_bytes(bytes(1000))
  keeper.ready.mkdir()
  monkeypatch.setattr(state_roads, "FETCHED_MOST", 1500)
  keeper._trim(HERE)
  assert (tmp_path / "osm/36/-116").exists() and not (tmp_path / "osm/40/-74").exists()


def test_a_state_has_its_own_bounds():
  name, bounds = state_bounds("us_state.UT", REPO)
  assert name == "Utah" and bounds[0] == pytest.approx(37.0, abs=.01) and 55_000 < tile_count(bounds) < 80_000
  assert state_bounds("us_state.XX", REPO) is None and state_bounds("ca_province.ON", REPO) is None
