import json

import pytest
import requests

from openpilot.starpilot.navigation import navtilesd
from openpilot.starpilot.navigation.navtilesd import Environment, Fetcher, TileDaemon, ahead_tiles
from openpilot.starpilot.navigation.offline_roads import OfflineState, TileStore, Usage, estimate, validate_area, area_tiles
from openpilot.starpilot.navigation.road_tiles import DATA_ZOOM, TileKey, decode_road_tile, world_xy
from openpilot.starpilot.navigation.tests.test_road_tiles import mvt

TILE = mvt([("primary", 2, [[(0, 0), (4096, 4096)]])])


class Response:
  def __init__(self, status, body=b""):
    self.status_code, self.body = status, body

  def iter_content(self, _size):
    yield self.body

  def close(self):
    pass


class Session:
  def __init__(self, status=200, body=TILE, error=None):
    self.status, self.body, self.error = status, body, error
    self.urls = []

  def get(self, url, params=None, timeout=None, stream=False):
    self.urls.append(url)
    assert params == {"access_token": "pk.test"} and stream
    if self.error:
      raise self.error
    return Response(self.status, self.body)

  def close(self):
    self.closed = getattr(self, "closed", 0) + 1


class Clock:
  def __init__(self):
    self.now = 1000.0

  def __call__(self):
    return self.now


def daemon(tmp_path, session=None, clock=None):
  clock = clock or Clock()
  store = TileStore(tmp_path, min_free_bytes=0)
  usage = Usage(tmp_path, clock=lambda: 1_790_000_000.0)
  fetcher = Fetcher(session or Session(), usage, clock=clock)
  result = TileDaemon(store, OfflineState(tmp_path), fetcher, clock=clock, wall=lambda: 1_790_000_000.0)
  result.usage = usage
  return result


def run(d, env, limit=10_000):
  for _ in range(limit):
    d.plan(env)
    wait = d.step(env)
    if wait is None:
      return
    d.clock.now += max(wait, 1e-6) if hasattr(d.clock, "now") else 0
  raise AssertionError("daemon never went idle")


def test_fetcher_stores_road_lines_and_counts_usage(tmp_path):
  d = daemon(tmp_path)
  raw = d.fetcher.fetch(TileKey(14, 1, 2), "pk.test")
  assert d.fetcher.session.urls == ["https://api.mapbox.com/v4/mapbox.mapbox-streets-v8/14/1/2.vector.pbf"]
  assert not decode_road_tile(TileKey(14, 1, 2), raw).empty
  assert d.usage.snapshot()["tiles"] == 1


@pytest.mark.parametrize("status,failure", [(401, "key"), (403, "key"), (429, "server"), (503, "server")])
def test_fetcher_backs_off_on_key_and_server_failures(tmp_path, status, failure):
  clock = Clock()
  d = daemon(tmp_path, Session(status=status), clock)
  assert d.fetcher.fetch(TileKey(14, 0, 0), "pk.test") is None
  assert d.fetcher.failure == failure and d.fetcher.blocked
  assert d.fetcher.fetch(TileKey(14, 0, 1), "pk.test") is None and len(d.fetcher.session.urls) == 1
  clock.now += 3600
  assert not d.fetcher.blocked


def test_fetcher_network_failure_and_empty_ocean_tile(tmp_path):
  d = daemon(tmp_path, Session(error=requests.ConnectionError()))
  assert d.fetcher.fetch(TileKey(14, 0, 0), "pk.test") is None and d.fetcher.failure == "network"
  d = daemon(tmp_path, Session(status=404))
  assert decode_road_tile(TileKey(14, 0, 0), d.fetcher.fetch(TileKey(14, 0, 0), "pk.test")).empty


def test_near_car_tiles_are_saved_as_you_drive(tmp_path):
  d = daemon(tmp_path)
  env = Environment(token="pk.test", network="cellular", onroad=True, map_enabled=True,
                    position=(36.1147, -115.1728), bearing=0.0)
  run(d, env)
  keys = ahead_tiles(36.1147, -115.1728, 0.0)
  assert all(d.store.has("driven", key) for key in keys)
  north = TileKey(DATA_ZOOM, int(world_xy(36.1147, -115.1728)[0]), int(world_xy(36.1147, -115.1728)[1]) - 3)
  assert north in keys, "the band ahead reaches past the near circle"
  # Turning it off keeps new tiles in the trimmed cache instead.
  OfflineState(tmp_path).set_settings({"saveDriven": False})
  env.position = (36.30, -115.1728)
  run(d, env)
  assert any(d.store.has("cache", key) for key in ahead_tiles(36.30, -115.1728, 0.0))


def test_map_off_or_offroad_fetches_nothing_near_the_car(tmp_path):
  d = daemon(tmp_path)
  for env in (Environment(token="pk.test", network="wifi", onroad=True, map_enabled=False, position=(36.1, -115.1)),
              Environment(token="pk.test", network="wifi", onroad=False, map_enabled=True, position=(36.1, -115.1)),
              Environment(token="", network="wifi", onroad=True, map_enabled=True, position=(36.1, -115.1))):
    run(d, env)
  assert d.fetcher.session.urls == []


def test_offline_area_downloads_only_on_wifi_then_completes(tmp_path):
  d = daemon(tmp_path)
  area = OfflineState(tmp_path).add_area({"latitude": 36.1147, "longitude": -115.1728, "radiusKm": 3, "name": "Strip"})
  run(d, Environment(token="pk.test", network="cellular"))
  assert d.fetcher.session.urls == []
  d.status(Environment(token="pk.test", network="cellular"), force=True)
  status = OfflineState(tmp_path).status()
  assert status is not None
  assert status["areas"][area["id"]]["state"] == "waiting_wifi"
  wifi = Environment(token="pk.test", network="wifi")
  run(d, wifi)
  tiles = area_tiles(area)
  assert all(d.store.has("saved", key) for key in tiles)
  d.status(wifi, force=True)
  status = OfflineState(tmp_path).status()
  assert status is not None
  assert status["areas"][area["id"]] == {"state": "complete", "total": len(tiles), "done": len(tiles), "failed": 0}
  assert OfflineState(tmp_path).areas()[0]["refreshed"] == 1_790_000_000.0
  fetched = len(d.fetcher.session.urls)
  run(d, wifi)
  assert len(d.fetcher.session.urls) == fetched, "a complete area is not downloaded twice"


def test_area_reuses_cached_tiles_and_deleted_area_tiles_become_cache(tmp_path):
  d = daemon(tmp_path)
  state = OfflineState(tmp_path)
  area = state.add_area({"latitude": 36.1147, "longitude": -115.1728, "radiusKm": 3})
  cached = area_tiles(area)[0]
  d.store.write("cache", cached, b"cached")
  run(d, Environment(token="pk.test", network="wifi"))
  assert d.store.path("saved", cached).read_bytes() == b"cached"
  assert len(d.fetcher.session.urls) == len(area_tiles(area)) - 1
  state.delete_area(area["id"])
  d.plan(Environment(token="pk.test", network="wifi"))
  d.last_trim = -1e9
  d.maintain()
  assert not any(d.store.has("saved", key) for key in area_tiles(area))
  assert d.store.has("cache", cached)


def test_route_corridor_is_prefetched_after_near_tiles(tmp_path):
  d = daemon(tmp_path)
  route = [(36.10, -115.17), (36.16, -115.17)]
  run(d, Environment(token="pk.test", network="cellular", onroad=True, route=route))
  from openpilot.starpilot.navigation.road_tiles import corridor_tiles
  assert all(d.store.find(key) is not None for key in corridor_tiles(route))


def test_reroute_and_clear_replace_download_plan(tmp_path):
  d = daemon(tmp_path)
  route = [(36.1, -115.1), (36.15, -115.1), (36.2, -115.2)]
  d.plan(Environment(route=route))
  old = list(d.route_plan)
  route[1] = (36.15, -115.3)
  d.plan(Environment(route=route))
  assert d.route_plan != old
  d.plan(Environment())
  assert d.route_plan == []


def test_storage_failure_pauses_until_retry(tmp_path, monkeypatch):
  d = daemon(tmp_path)
  d.state.add_area({"latitude": 36.1, "longitude": -115.1, "radiusKm": 2})
  env = Environment(token="pk.test", network="wifi")
  d.plan(env)
  with monkeypatch.context() as patch:
    patch.setattr(d.store, "write", lambda *args: False)
    d.step(env)
    for _ in range(3):
      d.clock.now += 1
      assert d.step(env) is None
    assert len(d.fetcher.session.urls) == 1
  d.clock.now += navtilesd.TRIM_INTERVAL_S
  assert d.step(env) == 0
  assert len(d.fetcher.session.urls) == 2


def test_incomplete_area_retries_missing_tiles(tmp_path):
  d = daemon(tmp_path, Session(body=b"invalid tile"))
  d.state.add_area({"latitude": 36.1, "longitude": -115.1, "radiusKm": 2})
  env = Environment(token="pk.test", network="wifi")
  run(d, env)
  progress = next(iter(d.progress.values()))
  assert progress.finished and progress.failed
  d.fetcher.session.body = TILE
  d.clock.now += navtilesd.SERVER_BACKOFF_S + 1
  run(d, env)
  progress = next(iter(d.progress.values()))
  assert progress.finished and progress.done == progress.total and not progress.failed


def test_repeated_refresh_does_not_double_count_saved_bytes(tmp_path, monkeypatch):
  d = daemon(tmp_path)
  area = d.state.add_area({"latitude": 36.1, "longitude": -115.1, "radiusKm": 2})
  d.state.mark_refreshed(area, d.wall() - navtilesd.AREA_REFRESH_SECONDS - 1)
  env = Environment(token="pk.test", network="wifi")
  run(d, env)
  saved = d.sizes["saved"]
  fetched = len(d.fetcher.session.urls)
  now = d.wall() + navtilesd.AREA_REFRESH_SECONDS + 1
  monkeypatch.setattr(d, "wall", lambda: now)
  monkeypatch.setattr(d.store, "age", lambda *args: navtilesd.AREA_REFRESH_SECONDS + 1)
  run(d, env)
  assert len(d.fetcher.session.urls) == fetched * 2
  assert d.sizes["saved"] == saved == d.store.size("saved")


def test_saved_cap_includes_promoted_tiles(tmp_path, monkeypatch):
  d = daemon(tmp_path)
  area = d.state.add_area({"latitude": 36.1, "longitude": -115.1, "radiusKm": 2})
  key = area_tiles(area)[0]
  d.store.write("cache", key, b"cached")
  monkeypatch.setattr(navtilesd, "SAVED_MAX_BYTES", 5)
  env = Environment(token="pk.test", network="wifi")
  d.plan(env)
  for _ in range(3):
    assert d.step(env) is None
  assert d.no_space and not d.store.has("saved", key)
  assert not d.fetcher.session.urls


def test_saved_coverage_wraps_at_date_line():
  area = {"latitude": 0., "longitude": 179.99, "radiusKm": 25}
  assert all(navtilesd.covered(key, [area]) for key in area_tiles(area))


def test_area_planning_is_bounded(tmp_path):
  with pytest.raises(ValueError, match="smaller"):
    validate_area({"latitude": 84, "longitude": 0, "radiusKm": 200})
  state = OfflineState(tmp_path)
  for _ in range(2):
    state.add_area({"latitude": 60, "longitude": 0, "radiusKm": 200})
  with pytest.raises(ValueError, match="smaller"):
    state.add_area({"latitude": 60, "longitude": 0, "radiusKm": 200})


def test_refresh_cannot_resurrect_concurrently_deleted_area(tmp_path, monkeypatch):
  import threading
  from openpilot.starpilot.navigation import offline_roads
  state = OfflineState(tmp_path)
  area = state.add_area({"latitude": 36.1, "longitude": -115.1, "radiusKm": 2})
  entered, release, deleted = threading.Event(), threading.Event(), threading.Event()
  write = offline_roads.write_json
  def blocked_write(*args):
    entered.set()
    assert release.wait(2)
    write(*args)
  monkeypatch.setattr(offline_roads, "write_json", blocked_write)
  refresh = threading.Thread(target=state.mark_refreshed, args=(area, 1))
  def remove():
    state.delete_area(area["id"])
    deleted.set()
  deletion = threading.Thread(target=remove)
  refresh.start()
  try:
    assert entered.wait(1)
    deletion.start()
    assert not deleted.wait(.05), "delete must serialize with the refresh write"
  finally:
    release.set()
    refresh.join(2)
    if deletion.ident is not None:
      deletion.join(2)
  assert deleted.is_set() and state.areas() == []


def test_area_validation_and_estimate(tmp_path):
  with pytest.raises(ValueError):
    validate_area({"latitude": 36, "longitude": -115, "radiusKm": 500})
  with pytest.raises(ValueError):
    validate_area({"latitude": float("nan"), "longitude": -115, "radiusKm": 10})
  area = validate_area({"latitude": 36.11471234, "longitude": -115.1, "radiusKm": 10, "name": "  Las   Vegas "})
  assert area["name"] == "Las Vegas" and area["latitude"] == 36.114712
  guess = estimate(36.1, -115.1, 10)
  actual = len(area_tiles({**area, "latitude": 36.1}))
  assert 0.7 < guess["tiles"] / actual < 1.4
  state = OfflineState(tmp_path)
  with pytest.raises(ValueError):
    state.delete_area("../../etc")
  with pytest.raises(ValueError):
    state.set_settings({"saveDriven": "yes"})
  (tmp_path / "areas").mkdir(exist_ok=True)
  (tmp_path / "areas" / ("a" * 32 + ".json")).write_text(json.dumps({"latitude": 1}))
  assert state.areas() == []


def test_usage_resets_each_month(tmp_path):
  now = [1_790_000_000.0]
  usage = Usage(tmp_path, clock=lambda: now[0])
  for _ in range(30):
    usage.add()
  assert usage.snapshot()["tiles"] == 30
  assert Usage(tmp_path, clock=lambda: now[0]).snapshot()["tiles"] == 25, "persisted every 25 requests"
  now[0] += 40 * 86400
  assert usage.snapshot()["tiles"] == 0


def test_status_reports_sizes_and_failure(tmp_path):
  d = daemon(tmp_path, Session(status=401))
  env = Environment(token="pk.test", network="wifi", onroad=True, map_enabled=True, position=(36.1, -115.1))
  run(d, env)
  d.status(env, force=True)
  status = OfflineState(tmp_path).status()
  assert status is not None
  assert status["failure"] == "key" and status["hasKey"] and status["network"] == "wifi"
  assert set(status["bytes"]) == {"saved", "driven", "cache"}
  assert navtilesd.FAILURE_KEY == "key"


def test_main_subscribes_to_registered_gps_carriers(monkeypatch):
  import sys
  from types import SimpleNamespace
  from openpilot.cereal.services import SERVICE_LIST
  from openpilot.starpilot.navigation import navtilesd, owner

  class SubscriptionsChecked(Exception):
    pass

  def submaster(services):
    assert len(services) == len(set(services))
    assert set(services) <= SERVICE_LIST.keys()
    assert {"gpsLocationExternal", "gpsLocation", "starpilotCarState"} <= set(services)
    assert "phoneGps" not in services
    assert services.count("starpilotNavigation") == 1
    assert "deviceState" in services
    raise SubscriptionsChecked

  messaging = SimpleNamespace(SubMaster=submaster)
  from openpilot import cereal
  monkeypatch.setattr(cereal, "messaging", messaging, raising=False)
  monkeypatch.setitem(sys.modules, "openpilot.cereal.messaging", messaging)
  monkeypatch.setattr(navtilesd, "TileDaemon", lambda: None)
  monkeypatch.setattr(owner, "NavigationOwner", lambda: None)
  monkeypatch.setattr(navtilesd.os, "nice", lambda _: None)
  with pytest.raises(SubscriptionsChecked):
    navtilesd.main()


def test_environment_passes_the_google_key_only_while_google_is_chosen():
  from types import SimpleNamespace
  from unittest.mock import patch
  from openpilot.starpilot.navigation import navtilesd
  class SubMaster:
    valid = {"deviceState": False, "starpilotNavigation": False}
    logMonoTime = {"deviceState": 0}

    def __getitem__(self, name):
      return None
  sm = SubMaster()
  settings = {"token": "pk.test", "mapProvider": "google", "googleKey": "AIzaSyFixtureKey_0123456789abcdef"}
  owner = SimpleNamespace(read=lambda: dict(settings))
  with patch("openpilot.starpilot.navigation.runtime.location", return_value=None):
    assert navtilesd._environment(sm, owner, True, 0).google_key == settings["googleKey"]
    settings["mapProvider"] = "mapbox"
    env = navtilesd._environment(sm, owner, True, 0)
  assert env.google_key == "" and env.token == "pk.test"


# ---- the 3D view's map

HOME = 36.1147, -115.1728


def with_view(**rest):
  return Environment(token="pk.test", view_enabled=True, **rest)


def test_details_come_with_every_tile_and_older_tiles_get_them_only_for_the_view(tmp_path):
  d = daemon(tmp_path)
  key = ahead_tiles(*HOME, None)[0]
  driving = {"token": "pk.test", "network": "cellular", "onroad": True, "position": HOME}
  run(d, Environment(map_enabled=True, **driving))
  tiles = len(d.fetcher.session.urls)
  assert d.store.detail_day(key) is not None and tiles == len(ahead_tiles(*HOME, None))
  # As tiles from before this were stored: lines only.
  for detail in tmp_path.rglob("*.rd"):
    detail.unlink()
  d.near_key = None
  run(d, Environment(map_enabled=True, **driving))
  assert len(d.fetcher.session.urls) == tiles, "the overlay has all it needs"
  run(d, with_view(network="cellular", onroad=True, position=HOME))
  assert len(d.fetcher.session.urls) == 2 * tiles and d.store.detail_day(key) is not None
  assert not list(tmp_path.glob("cache/**/*.rt")), "a tile fetched again stays where it was"


def test_parked_on_wifi_everything_within_a_drive_is_fetched_once(tmp_path):
  d = daemon(tmp_path)
  run(d, with_view(network="cellular", onroad=True, position=HOME))
  before = len(d.fetcher.session.urls)
  run(d, with_view(network="cellular"))
  assert len(d.fetcher.session.urls) == before, "never over a phone's data"
  run(d, with_view(network="wifi"))  # no GPS in the garage: where the drive ended is known
  around = navtilesd.tiles_in_radius(*HOME, navtilesd.HOME_RADIUS_M)
  assert 400 < len(around) < 900 and all(d.store.detail_day(key) is not None for key in around)
  after = len(d.fetcher.session.urls)
  assert after == len(set(d.fetcher.session.urls)), "nothing twice"
  d.clock.now += navtilesd.HOME_AGAIN_S + 1
  run(d, with_view(network="wifi"))
  assert len(d.fetcher.session.urls) == after
  again = daemon(tmp_path)
  assert again.parked_at == pytest.approx(HOME), "also after a restart"
  run(d, Environment(token="pk.test", network="wifi"))
  assert not d.home


def test_most_of_the_months_free_tiles_are_left_for_driving(tmp_path):
  d = daemon(tmp_path)
  d.usage.add(int(200_000 * navtilesd.HOME_BUDGET) + 1)
  run(d, with_view(network="wifi", position=HOME))
  assert not d.fetcher.session.urls
  run(d, with_view(network="wifi", onroad=True, position=HOME))
  assert d.fetcher.session.urls


def test_roads_driven_often_are_kept_and_old_ones_go(tmp_path, monkeypatch):
  from openpilot.starpilot.navigation import offline_roads
  from openpilot.starpilot.navigation.offline_roads import DAY, UNUSED_DAYS, DrivenDays
  now = [2_000_000_000.0]
  monkeypatch.setattr(offline_roads, "_wall", lambda: now[0])
  store = TileStore(tmp_path, min_free_bytes=0)
  often, once, fresh = (TileKey(14, 1, y) for y in range(3))
  for key in (often, once, fresh):
    assert store.write_detail("driven", key, b"d" * 50) and store.write("driven", key, b"t" * 50)
  days = DrivenDays(tmp_path, clock=lambda: now[0])
  days.visit(once)
  for _ in range(6):
    now[0] += DAY
    assert days.visit(often) and not days.visit(often)
  days.flush()
  days = DrivenDays(tmp_path, clock=lambda: now[0])
  assert days.counts() == {often: 6, once: 1}
  import os
  for key, age in ((often, UNUSED_DAYS + 40), (once, UNUSED_DAYS + 40), (fresh, 1)):
    for path in (store.path("driven", key), store.path("driven", key).with_suffix(".rd")):
      os.utime(path, (now[0] - age * DAY,) * 2)
  assert store.trim("driven", 10_000, days.counts()) == 200
  assert store.has("driven", often) and store.has("driven", fresh) and not store.has("driven", once)
  assert store.detail_day(once) is None and not list(tmp_path.rglob("0/*")) and len(list((tmp_path / "driven").rglob("*.r?"))) == 4
  # Too many: the one least worth keeping goes first, both of its files.
  assert store.trim("driven", 150, days.counts()) == 100 and store.has("driven", often)


# States chosen in the app

def test_a_states_roads_follow_its_maps_on_wifi(tmp_path):
  import json
  from types import SimpleNamespace
  from openpilot.starpilot.navigation import navtilesd
  from openpilot.starpilot.navigation.offline_owner import OfflineMapsOwner
  from openpilot.starpilot.navigation.offline_roads import OfflineState, TileStore
  from openpilot.starpilot.navigation.road_detail import Detail, encode
  from openpilot.starpilot.navigation.state_roads import cell_path

  store, state, now = TileStore(tmp_path, min_free_bytes=0), OfflineState(tmp_path), [100.0]
  asked = []

  def fetch(key, token):
    asked.append(key)
    return b"lines"
  fetcher = SimpleNamespace(fetch=fetch, blocked=False, failure=None, detail=encode(Detail(), 20_000), connected=lambda network, token: None)
  daemon = navtilesd.TileDaemon(store, state, fetcher, clock=lambda: now[0], wall=lambda: 1.8e9 + now[0])
  # Two cells wide; the state map says that the western one is water.
  state.add_state("us_state.UT", "Utah", [32.05, -81.2, 32.1, -80.8])
  maps = tmp_path / "offline/generations" / ("b" * 64)
  maps.mkdir(parents=True)
  (maps.parents[1] / "current.json").write_text(json.dumps({"version": 1, "generation": "b" * 64}))
  (maps / "receipt.json").write_text(json.dumps({"tiles": [{"path": cell_path((128, -324)), "empty": True}, {"path": cell_path((128, -325)), "empty": False}]}))
  daemon.keeper.offline = tmp_path / "offline"

  def steps(network, count=600, onroad=False):
    env = navtilesd.Environment(token="pk", network=network, onroad=onroad)
    daemon.plan(env)
    for _ in range(count):
      now[0] += 0.2
      daemon.step(env)
    daemon.plan(env)
    daemon.status(env, force=True)
    return OfflineMapsOwner(tmp_path, wall=lambda: 1.8e9 + now[0]).snapshot()["states"][0]["progress"]
  assert steps("cellular")["state"] == "waiting_wifi" and steps("wifi", onroad=True)["state"] == "waiting_wifi" and not asked
  done = steps("wifi")
  assert done["state"] == "complete" and done["done"] == done["total"] > len(asked) > 10
  assert all(navtilesd.lat_lon(key.x, key.y)[1] < -80.99 for key in asked)
  count = len(asked)
  steps("wifi")
  assert len(asked) == count  # complete, also after a restart:
  daemon = navtilesd.TileDaemon(store, state, fetcher, clock=lambda: now[0], wall=lambda: 1.8e9 + now[0])
  steps("wifi")
  assert len(asked) == count
  # The sweep leaves its tiles alone until it is taken off the list.
  daemon.sweep_needed = True
  daemon.sweep_saved()
  assert store.has("saved", asked[0])
  OfflineMapsOwner(tmp_path).action({"action": "deleteState", "token": "us_state.UT"})
  daemon.plan(navtilesd.Environment(token="pk", network="wifi"))
  daemon.sweep_saved()
  assert not store.has("saved", asked[0]) and store.find(asked[0]) is not None


def test_a_state_leaves_free_tiles_for_driving(tmp_path):
  from types import SimpleNamespace
  from openpilot.starpilot.navigation import navtilesd
  from openpilot.starpilot.navigation.offline_roads import OfflineState, TileStore
  state, asked = OfflineState(tmp_path), []
  state.add_state("us_state.UT", "Utah", [32.0, -81.2, 32.1, -81.0])
  fetcher = SimpleNamespace(fetch=lambda key, token: asked.append(key), blocked=False, failure=None, detail=b"", connected=lambda network, token: None)
  daemon = navtilesd.TileDaemon(TileStore(tmp_path, min_free_bytes=0), state, fetcher)
  daemon.usage.add(165_000)
  env = navtilesd.Environment(token="pk", network="wifi")
  daemon.plan(env)
  assert daemon.step(env) is None and not asked
  daemon.status(env, force=True)
  assert state.status()["states"]["us_state.UT"]["state"] == "waiting_month"


def test_one_lost_request_does_not_stop_the_map_and_another_network_starts_afresh(tmp_path):
  clock, session = Clock(), Session(error=requests.ConnectionError())
  d = daemon(tmp_path, session, clock)
  d.fetcher.connected("cellular", "pk.test")
  waits = []
  for _ in range(4):
    assert d.fetcher.fetch(TileKey(14, 0, 0), "pk.test") is None
    waits.append(d.fetcher.blocked_until - clock.now)
    clock.now = d.fetcher.blocked_until
  assert waits == [2.0, 8.0, 15.0, 15.0] and session.closed == 4  # no connection of a network that is gone is used again
  d.fetcher.fetch(TileKey(14, 0, 0), "pk.test")
  d.fetcher.connected("cellular", "pk.test")
  assert d.fetcher.blocked
  d.fetcher.connected("wifi", "pk.test")
  assert not d.fetcher.blocked and d.fetcher.failure is None
  # A server that wants fewer requests is not asked again sooner because of that.
  session.error, session.status = None, 429
  d.fetcher.fetch(TileKey(14, 0, 0), "pk.test")
  d.fetcher.connected("cellular", "pk.test")
  assert d.fetcher.blocked and d.fetcher.failure == "server"
