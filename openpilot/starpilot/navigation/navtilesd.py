"""Road-line tile downloader for the Android Auto map overlay, the 3D view and offline areas.

The only process that requests map tiles. The renderer reads tiles from disk
and never touches the network, so a slow or metered connection can never stall
a frame. Priorities, highest first:

  1. Tiles around the car and ahead of it, while the map overlay is on a layout or the 3D view uses the map.
  2. The active route's corridor.
  3. Offline areas, only on Wi-Fi or Ethernet.
  4. For the 3D view, everything within a drive of where the car is parked, only on Wi-Fi or Ethernet.
  5. The states chosen for the speed limit maps, only on Wi-Fi or Ethernet, with what the month has left.

Beside them it keeps OpenStreetMap's roads around the car, which have the lane counts, see ``state_roads``.

Every request counts toward the month's Mapbox usage shown in Galaxy.
"""

from __future__ import annotations

from openpilot.starpilot.galaxy.companion import phone_uplink_active

import math
import os
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import requests

from openpilot.starpilot.navigation.google_tiles import GoogleTiles
from openpilot.starpilot.navigation.offline_roads import (
  AREA_REFRESH_SECONDS, CACHE_MAX_BYTES, DAY, DRIVEN_MAX_BYTES, SAVED_MAX_BYTES, DrivenDays, OfflineState, TileStore, Usage, area_tiles,
  read_json, write_json,
)
from openpilot.starpilot.navigation.state_roads import StateRoadsKeeper, cell_of, cell_path, tiles_across
from openpilot.starpilot.navigation.road_detail import SUFFIX, encode, read_tile
from openpilot.starpilot.system.memory import give_back
from openpilot.starpilot.navigation.road_tiles import (
  DATA_ZOOM, MAX_DOWNLOAD_BYTES, MVT_URL, TileFormatError, TileKey, corridor_tiles, encode_road_tile, lat_lon,
  meters_per_tile, tiles_in_radius, world_xy,
)

NEAR_RADIUS_M = 2500.0
AHEAD_M = 6000.0
REQUEST_TIMEOUT = (4.0, 10.0)
NETWORK_BACKOFF_S, SERVER_BACKOFF_S, KEY_BACKOFF_S = 15.0, 30.0, 300.0
SOON_S = 2.0                    # after the first failure of a kind; a phone's hotspot loses a request now and then, and some answer 403 themselves
AREA_INTERVAL_S = 0.12          # at most ~8 offline-area tiles a second
STATUS_INTERVAL_S = 2.0
TRIM_INTERVAL_S = 300.0
LAYOUT_CHECK_S = 15.0
FAILURE_NETWORK, FAILURE_KEY, FAILURE_SERVER, FAILURE_BUDGET = "network", "key", "server", "budget"
BUDGET_RECHECK_S = 3600.0
HOME_RADIUS_M = 25_000.0        # around the parked car, some 550 tiles or 20 MB
HOME_MOVED_M = 4000.0           # parked this far from last time: look again
HOME_AGAIN_S = 6 * 3600.0
HOME_BUDGET = 0.5               # of the month's free tiles, after which only what is needed right now is fetched
DRIVEN_THROUGH_M = 300.0
STATE_BUDGET = 0.8              # of the month's free tiles; the rest is for driving
STATE_LOOKS = 400               # tiles found on the comma that one step passes over


@dataclass
class Environment:
  """What the loop observed this second."""
  token: str = ""
  google_key: str = ""              # only while Google is the chosen map style
  network: str = "offline"          # offline, cellular, wifi
  onroad: bool = False
  map_enabled: bool = False         # the overlay needs lines, or
  view_enabled: bool = False        # the 3D view, which needs the details too
  position: tuple[float, float] | None = None
  bearing: float | None = None
  route: list[tuple[float, float]] = field(default_factory=list)


def ahead_tiles(latitude: float, longitude: float, bearing: float | None, near_m: float = NEAR_RADIUS_M,
                ahead_m: float = AHEAD_M) -> list[TileKey]:
  """Tiles around the car, then a band along its heading."""
  keys = tiles_in_radius(latitude, longitude, near_m)
  if bearing is None or not math.isfinite(bearing):
    return keys
  x, y = world_xy(latitude, longitude)
  step = 0.5
  reach = ahead_m / max(1.0, meters_per_tile(latitude))
  dx, dy = math.sin(math.radians(bearing)), -math.cos(math.radians(bearing))
  seen = set(keys)
  wrap = 1 << DATA_ZOOM
  distance = 0.0
  while distance <= reach:
    for side in (-1, 0, 1):
      sx, sy = x + dx * distance - dy * side * 0.6, y + dy * distance + dx * side * 0.6
      key = TileKey(DATA_ZOOM, int(math.floor(sx)) % wrap, int(math.floor(sy)))
      if 0 <= key.y < wrap and key not in seen:
        seen.add(key)
        keys.append(key)
    distance += step
  return keys


class Fetcher:
  """One Mapbox request per tile, reduced to road lines before it is stored."""

  def __init__(self, session=None, usage: Usage | None = None, clock: Callable[[], float] = time.monotonic):
    self.session = session or requests.Session()
    self.usage = usage
    self.clock = clock
    self.blocked_until = 0.0
    self.failure: str | None = None
    self.detail = b""  # of the tile fetched last
    self._reached = ("", "")
    self._failed = 0  # times in a row

  @property
  def blocked(self) -> bool:
    return self.clock() < self.blocked_until

  def _block(self, failure: str, seconds: float) -> None:
    self._failed = self._failed + 1 if failure == self.failure else 1
    self.failure = failure
    self.blocked_until = self.clock() + min(seconds, SOON_S * 4.0 ** (self._failed - 1))
    if failure == FAILURE_NETWORK:
      self.session.close()  # its open connections may belong to a network that is gone

  def connected(self, network: str, token: str) -> None:
    """Another network or key: what failed with the last one says nothing about it."""
    if (network, token) != self._reached:
      if self._reached != ("", "") and self.failure in (FAILURE_NETWORK, FAILURE_KEY):
        self.failure, self.blocked_until, self._failed = None, 0.0, 0
        self.session.close()
      self._reached = network, token

  def fetch(self, key: TileKey, token: str) -> bytes | None:
    """Encoded road tile, or None after recording why it could not be fetched."""
    if self.blocked or not token:
      return None
    if self.usage is not None:
      from openpilot.starpilot.navigation.mapbox_budget import FREE, STOP_FRACTION
      if self.usage.snapshot()["tiles"] >= int(FREE["vectorTiles"] * STOP_FRACTION):
        self.failure, self.blocked_until = FAILURE_BUDGET, self.clock() + BUDGET_RECHECK_S  # free tiles for the month are used up; resumes on the 1st
        return None
    if self.usage is not None:
      self.usage.add()
    try:
      response = self.session.get(MVT_URL.format(z=key.z, x=key.x, y=key.y), params={"access_token": token},
                                  timeout=REQUEST_TIMEOUT, stream=True)
      try:
        status = response.status_code
        data = b""
        if status == 200:
          chunks = []
          size = 0
          for chunk in response.iter_content(64 * 1024):
            size += len(chunk)
            if size > MAX_DOWNLOAD_BYTES:
              raise TileFormatError("tile too large")
            chunks.append(chunk)
          data = b"".join(chunks)
      finally:
        response.close()
    except requests.RequestException:
      self._block(FAILURE_NETWORK, NETWORK_BACKOFF_S)
      return None
    except TileFormatError:
      return None
    if status in (401, 403):
      self._block(FAILURE_KEY, KEY_BACKOFF_S)
      return None
    if status == 429 or status >= 500:
      self._block(FAILURE_SERVER, SERVER_BACKOFF_S)
      return None
    if status in (204, 404):
      data = b""          # nothing mapped here (open water): store an empty tile so it is not asked again
    elif status != 200:
      return None
    try:
      roads, detail = read_tile(data)
      self.detail = encode(detail, int(time.time() // DAY))  # noqa: TID251 - a date
    except (TileFormatError, OSError, EOFError, ValueError):
      return None
    self.failure = None
    return encode_road_tile(roads)


class AreaProgress:
  """Walks one offline area's tiles once, counting what is already saved."""

  def __init__(self, area: dict, store: TileStore, refresh: bool):
    self.area = area
    self.tiles = area_tiles(area)
    self.total = len(self.tiles)
    self.done = 0
    self.index = 0
    self.failed = 0
    self.refresh = refresh
    self.store = store
    self.recorded = False
    self.completed_at = area.get("refreshed", 0)
    self.retry_after = 0.0

  @property
  def finished(self) -> bool:
    return self.index >= self.total

  def pending(self) -> Iterator[TileKey]:
    """Keys still to download; tiles found on disk are moved into saved/ along the way."""
    while self.index < self.total:
      key = self.tiles[self.index]
      age = self.store.age("saved", key)
      if age is not None and (not self.refresh or age < AREA_REFRESH_SECONDS):
        self.index += 1
        self.done += 1
        continue
      yield key
      return


class StateProgress:
  """Walks the tiles of one state, west to east, without those that the state map says have no roads."""

  def __init__(self, state: dict, has_roads: Callable[[TileKey], bool], refresh: bool):
    self.state, self.has_roads, self.refresh = state, has_roads, refresh
    self.x0, self.x1, self.y0, self.y1 = tiles_across(state["bounds"])
    self.total = (self.x1 - self.x0 + 1) * (self.y1 - self.y0 + 1)
    self.index = self.done = self.failed = 0
    self.finished = bool(state["refreshed"]) and not refresh
    if self.finished:
      self.index = self.done = self.total
    self.recorded = self.finished
    self.retry_after = 0.0

  def key(self) -> TileKey | None:
    if self.index >= self.total:
      return None
    column, row = divmod(self.index, self.y1 - self.y0 + 1)
    return TileKey(DATA_ZOOM, self.x0 + column, self.y0 + row)

  def holds(self, key: TileKey) -> bool:
    return self.x0 <= key.x <= self.x1 and self.y0 <= key.y <= self.y1

  def next(self, passed: bool) -> None:
    self.index += 1
    self.done += passed
    self.failed += not passed
    self.finished = self.index >= self.total


def _shape(area: dict) -> tuple:
  return area["latitude"], area["longitude"], area["radiusKm"]


def covered(key: TileKey, areas: list[dict]) -> bool:
  """Whether any offline area still needs this tile (circle against the tile square)."""
  for area in areas:
    cx, cy = world_xy(area["latitude"], area["longitude"], key.z)
    reach = area["radiusKm"] * 1000.0 / max(1.0, meters_per_tile(area["latitude"], key.z))
    tx = key.x + round((cx - key.x) / (1 << key.z)) * (1 << key.z)
    nx, ny = min(max(cx, tx), tx + 1), min(max(cy, key.y), key.y + 1)
    if (nx - cx) ** 2 + (ny - cy) ** 2 <= reach * reach:
      return True
  return False


class TileDaemon:
  def __init__(self, store: TileStore | None = None, state: OfflineState | None = None, fetcher: Fetcher | None = None,
               clock: Callable[[], float] = time.monotonic, wall: Callable[[], float] = time.time):  # noqa: TID251
    self.store = store or TileStore()
    self.state = state or OfflineState(self.store.root)
    self.usage = Usage(self.store.root)
    self.days = DrivenDays(self.store.root, clock=wall)
    self.fetcher = fetcher or Fetcher(usage=self.usage, clock=clock)
    self.clock, self.wall = clock, wall
    self.urgent: deque[TileKey] = deque()
    self.urgent_kind = "cache"
    self.route_plan: list[TileKey] = []
    self.route_index = 0
    self.route_key: tuple | None = None
    self.near_key: tuple | None = None
    self.progress: dict[str, AreaProgress] = {}
    self.known_areas: dict[str, dict] = {}
    self.states: dict[str, StateProgress] = {}
    self.empty_cells: dict[tuple[int, int], bool] = {}
    self.state_maps: Path | None = None
    self.empty_paths: set[str] = set()
    self.keeper = StateRoadsKeeper(self.store.root, _state_maps_root())
    self.home: deque[TileKey] = deque()
    self.home_at: tuple[float, float] | None = None
    self.home_done = -math.inf
    self.want_details = False
    self.parked_at = self._read_parked()  # where the last drive ended, for when there is no GPS in the garage
    self._parked_saved = self.parked_at
    self._was_onroad = False
    self.sweep_needed = True
    self.last_area_fetch = 0.0
    self.last_status = -math.inf
    self.last_trim = -math.inf
    self.no_space = False
    self.storage_retry_after = 0.0
    self.saved_full_at: int | None = None
    self.sizes = dict.fromkeys(("saved", "driven", "cache"), 0)

  # ---- planning

  def _read_parked(self) -> tuple[float, float] | None:
    value = read_json(self.store.root / "parked.json", 4096)
    try:
      latitude, longitude = float(value["latitude"]), float(value["longitude"])
    except (TypeError, KeyError, ValueError):
      return None
    return (latitude, longitude) if -84 < latitude < 84 and -180 <= longitude <= 180 else None

  def _save_parked(self) -> None:
    if self.parked_at is None or self.parked_at == self._parked_saved:
      return
    try:
      write_json(self.store.root / "parked.json", {"latitude": self.parked_at[0], "longitude": self.parked_at[1]})
      self._parked_saved = self.parked_at
    except OSError:
      pass

  def plan(self, env: Environment) -> None:
    settings = self.state.settings()
    if env.view_enabled != self.want_details:
      self.want_details, self.near_key, self.route_index = env.view_enabled, None, 0
    if env.onroad and env.position is not None and (env.map_enabled or env.view_enabled):
      for key in tiles_in_radius(*env.position, DRIVEN_THROUGH_M):
        if self.days.visit(key):
          self.store.touch(key)
      lat, lon = env.position
      cell = (round(lat * 200), round(lon * 200), None if env.bearing is None else round(env.bearing / 30))
      if cell != self.near_key:
        self.near_key = cell
        self.urgent = deque(key for key in ahead_tiles(lat, lon, env.bearing))
    else:
      self.near_key = None
      self.urgent.clear()
    self.urgent_kind = "driven" if settings["saveDriven"] else "cache"

    self._plan_home(env)

    route_key = tuple(env.route)
    if route_key != self.route_key:
      self.route_key = route_key
      self.route_plan = corridor_tiles(env.route) if len(env.route) >= 2 else []
      self.route_index = 0

    areas = {area["id"]: area for area in self.state.areas()}
    removed = [area_id for area_id in self.known_areas if area_id not in areas]
    if removed:
      self.sweep_needed = True
    for area_id in removed:
      self.progress.pop(area_id, None)
    for area_id, area in areas.items():
      progress = self.progress.get(area_id)
      stale = bool(area.get("refreshed")) and self.wall() - area["refreshed"] > AREA_REFRESH_SECONDS
      retry = progress is not None and progress.finished and (
        progress.failed and self.clock() >= progress.retry_after or
        progress.recorded and stale and self.wall() - progress.completed_at > AREA_REFRESH_SECONDS)
      if progress is None or _shape(progress.area) != _shape(area) or retry:
        self.progress[area_id] = AreaProgress(area, self.store, refresh=stale)
    self.known_areas = areas
    self._plan_states()

  def _plan_states(self) -> None:
    states = {state["token"]: state for state in self.state.states()}
    for token in [token for token in self.states if token not in states]:
      del self.states[token]
      self.sweep_needed = True
    for token, state in states.items():
      progress = self.states.get(token)
      stale = bool(state["refreshed"]) and self.wall() - state["refreshed"] > AREA_REFRESH_SECONDS
      again = progress is not None and progress.finished and (
        not state["refreshed"] and progress.recorded or progress.recorded and stale or progress.failed and self.clock() >= progress.retry_after)
      if progress is None or again:
        self.states[token] = StateProgress(state, self._has_roads, stale)

  def _has_roads(self, key: TileKey) -> bool:
    """False only where the downloaded state map says that there are none, such as at sea."""
    maps = self.keeper.downloaded()
    if maps != self.state_maps:
      self.state_maps, self.empty_cells = maps, {}
      receipt = read_json(maps / "receipt.json", 64 << 20) if maps is not None else None
      try:
        self.empty_paths = {tile["path"] for tile in receipt["tiles"] if tile["empty"]}
      except (KeyError, TypeError):
        self.empty_paths = set()
    if not self.empty_paths:
      return True
    for dx, dy in ((0.001, 0.001), (0.999, 0.001), (0.001, 0.999), (0.999, 0.999)):
      cell = cell_of(*lat_lon(key.x + dx, key.y + dy))
      if cell not in self.empty_cells:
        self.empty_cells[cell] = cell_path(cell) in self.empty_paths
      if not self.empty_cells[cell]:
        return True
    return False

  def _plan_home(self, env: Environment) -> None:
    """Parked on Wi-Fi: get what the next drive may need, so that it needs no connection."""
    if env.position is not None:
      self.parked_at = env.position
    if self._was_onroad and not env.onroad:
      self._save_parked()
    self._was_onroad = env.onroad
    at = self.parked_at
    if env.onroad or not env.view_enabled or env.network != "wifi" or at is None:
      self.home.clear()
      self.home_at = None
      return
    moved = math.inf
    if self.home_at is not None:
      (x, y), (u, v) = world_xy(*at), world_xy(*self.home_at)
      moved = math.hypot(x - u, y - v) * meters_per_tile(at[0])
    if moved > HOME_MOVED_M or not self.home and self.clock() - self.home_done > HOME_AGAIN_S:
      self.home_at, self.home_done = at, self.clock()
      self.home = deque(tiles_in_radius(*at, HOME_RADIUS_M))

  # ---- work

  def _missing(self, key: TileKey, *, refresh: bool = False) -> bool:
    """Whether a tile must be downloaded: it is not there, lacks the details the 3D view needs, or is outdated."""
    if self.store.find(key) is None:
      return True
    if not self.want_details:
      return False
    day = self.store.detail_day(key)
    return day is None or refresh and self.wall() / DAY - day > AREA_REFRESH_SECONDS / DAY

  def _where(self, key: TileKey, kind: str) -> str:
    """A tile fetched again goes where it already is."""
    path = self.store.find(key)
    return kind if path is None else path.parent.parent.parent.name

  def _store(self, kind: str, key: TileKey, data: bytes) -> bool:
    sizes = {name: self._tile_size(name, key) for name in self.sizes}
    self.store.write_detail(kind, key, self.fetcher.detail)
    ok = self.store.write(kind, key, data)
    if ok:
      for name in self.sizes:
        self.sizes[name] = max(0, self.sizes[name] + self._tile_size(name, key) - sizes[name])
    self.no_space = not ok
    if not ok:
      # A replace may have succeeded before a directory-sync failure.
      self.sizes = {name: self.store.size(name) for name in self.sizes}
      self.storage_retry_after = self.clock() + TRIM_INTERVAL_S
    return ok

  def _tile_size(self, kind: str, key: TileKey) -> int:
    total = 0
    for path in ((lines := self.store.path(kind, key)), lines.with_suffix(SUFFIX)):
      try:
        total += path.stat().st_size
      except OSError:
        pass
    return total

  def _promote(self, kind: str, key: TileKey) -> bool:
    sizes = {name: self._tile_size(name, key) for name in self.sizes}
    promoted = self.store.promote(kind, key)
    for name in self.sizes:
      self.sizes[name] = max(0, self.sizes[name] + self._tile_size(name, key) - sizes[name])
    return promoted

  def _urgent_job(self) -> TileKey | None:
    while self.urgent:
      key = self.urgent.popleft()
      if self._missing(key):
        return key
      if self.urgent_kind == "driven":
        self._promote("driven", key)
      self.store.touch(key)
    return None

  def _route_job(self) -> TileKey | None:
    while self.route_index < len(self.route_plan):
      key = self.route_plan[self.route_index]
      self.route_index += 1
      if self._missing(key):
        return key
    return None

  def _home_job(self) -> TileKey | None:
    if self.usage.snapshot()["tiles"] > HOME_BUDGET * self.usage.snapshot()["freeTiles"]:
      self.home.clear()
    while self.home:
      key = self.home.popleft()
      if self._missing(key, refresh=True):
        return key
    return None

  def step(self, env: Environment) -> float | None:
    """Do at most one download. Returns seconds to wait before the next step, or None when idle."""
    self.fetcher.connected(env.network, env.token)
    if env.network == "offline" or not env.token or self.fetcher.blocked:
      return None
    if self.clock() < self.storage_retry_after:
      return None
    if not self.store.has_space():
      self.no_space = True
      return None
    self.no_space = False
    key = self._urgent_job()
    if key is not None:
      data = self.fetcher.fetch(key, env.token)
      if data is not None:
        if not self._store(self._where(key, self.urgent_kind), key, data):
          self.urgent.appendleft(key)
      elif self.fetcher.blocked:
        self.urgent.appendleft(key)
      return 0.0
    key = self._route_job()
    if key is not None:
      data = self.fetcher.fetch(key, env.token)
      if data is not None:
        if not self._store(self._where(key, "cache"), key, data):
          self.route_index -= 1
      elif self.fetcher.blocked:
        self.route_index -= 1
      return 0.0
    if env.network != "wifi":
      return None
    if self.saved_full_at == self.sizes["saved"]:
      self.no_space = True
      return None
    for progress in self.progress.values():
      key = None if progress.finished else next(progress.pending(), None)
      if key is None:
        if progress.finished and not progress.recorded and progress.failed == 0:
          progress.recorded = True
          progress.completed_at = self.wall()
          self.state.mark_refreshed(progress.area, progress.completed_at)
        continue
      cached = self.store.find(key) if not progress.refresh else None
      if cached is not None:
        size = cached.stat().st_size
        if self.sizes["saved"] + size > SAVED_MAX_BYTES:
          self.no_space = True
          self.saved_full_at = self.sizes["saved"]
          return None
        if self._promote("saved", key):
          progress.done += 1
          progress.index += 1
          return 0.0
      if self.sizes["saved"] >= SAVED_MAX_BYTES and not self.store.has("saved", key):
        self.no_space = True
        return None
      wait = AREA_INTERVAL_S - (self.clock() - self.last_area_fetch)
      if wait > 0:
        return wait
      self.last_area_fetch = self.clock()
      data = self.fetcher.fetch(key, env.token)
      saved = self.store.path("saved", key)
      old_size = saved.stat().st_size if saved.is_file() else 0
      if data is not None and self.sizes["saved"] + len(data) - old_size > SAVED_MAX_BYTES:
        self.no_space = True
        self.saved_full_at = self.sizes["saved"]
        return None
      if data is not None and self._store("saved", key, data):
        progress.done += 1
        progress.index += 1
      elif not self.fetcher.blocked and not self.no_space:
        progress.failed += 1
        progress.index += 1
        progress.retry_after = self.clock() + SERVER_BACKOFF_S
      return 0.0
    return self._step_home(env)

  def _step_states(self, env: Environment) -> float | None:
    """The states' tiles, behind everything else. One that is stored already costs a look, not a download."""
    if env.onroad:
      return None
    for token, progress in self.states.items():
      if progress.finished:
        if not progress.recorded and not progress.failed:
          progress.recorded = True
          self.state.mark_state(token, self.wall())
        continue
      for _ in range(STATE_LOOKS):
        if (key := progress.key()) is None:
          break
        age = self.store.age("saved", key)
        stored = age is not None and (not progress.refresh or age < AREA_REFRESH_SECONDS) and self.store.detail_day(key) is not None
        if not stored and progress.has_roads(key):
          break
        progress.next(True)
      else:
        return 0.0
      if key is None:
        return 0.0
      if self.over_state_budget() or self.sizes["saved"] >= SAVED_MAX_BYTES:
        self.no_space = self.no_space or self.sizes["saved"] >= SAVED_MAX_BYTES
        return None
      wait = AREA_INTERVAL_S - (self.clock() - self.last_area_fetch)
      if wait > 0:
        return wait
      cached = self.store.find(key)
      if cached is not None and not progress.refresh and self.store.detail_day(key) is not None and self._promote("saved", key):
        progress.next(True)
        return 0.0
      self.last_area_fetch = self.clock()
      data = self.fetcher.fetch(key, env.token)
      if data is not None and self._store("saved", key, data):
        progress.next(True)
      elif not self.fetcher.blocked and not self.no_space:
        progress.next(False)
        progress.retry_after = self.clock() + 3600.0
      return 0.0
    return None

  def over_state_budget(self) -> bool:
    usage = self.usage.snapshot()
    return usage["tiles"] >= STATE_BUDGET * usage["freeTiles"]

  def _step_home(self, env: Environment) -> float | None:
    wait = AREA_INTERVAL_S - (self.clock() - self.last_area_fetch)
    if self.home and wait > 0:
      return wait
    if (key := self._home_job()) is None:
      return self._step_states(env)
    self.last_area_fetch = self.clock()
    data = self.fetcher.fetch(key, env.token)
    if data is not None:
      self._store(self._where(key, self.urgent_kind), key, data)
    elif self.fetcher.blocked:
      self.home.appendleft(key)
    return 0.0

  def sweep_saved(self) -> None:
    """Tiles of deleted areas become ordinary cache."""
    if not self.sweep_needed:
      return
    self.sweep_needed = False
    areas = list(self.known_areas.values())
    orphans = set()
    for directory, _, names in os.walk(self.store.root / "saved"):
      parts = Path(directory).parts[-2:]
      for name in names:
        try:
          key = TileKey(int(parts[0]), int(parts[1]), int(name.split(".")[0]))
        except (ValueError, IndexError):
          continue
        if not covered(key, areas) and not any(state.holds(key) for state in self.states.values()):
          orphans.add(key)
    self.store.demote_saved(orphans)

  def maintain(self) -> bool:
    now = self.clock()
    if now - self.last_trim < TRIM_INTERVAL_S:
      return False
    self.last_trim = now
    self.sweep_saved()
    self.days.flush()
    self._save_parked()
    days = self.days.counts()
    self.sizes["cache"] = self.store.trim("cache", CACHE_MAX_BYTES, days)
    self.sizes["driven"] = self.store.trim("driven", DRIVEN_MAX_BYTES, days)
    self.sizes["saved"] = self.store.size("saved")
    self.usage.flush()
    return True

  def status(self, env: Environment, *, force: bool = False) -> None:
    now = self.clock()
    if not force and now - self.last_status < STATUS_INTERVAL_S:
      return
    self.last_status = now
    areas = {}
    active = next((area_id for area_id, progress in self.progress.items() if not progress.finished), None)
    for area_id, progress in self.progress.items():
      if progress.finished:
        state = "complete" if progress.failed == 0 else "incomplete"
      elif self.no_space:
        state = "no_space"
      elif env.network != "wifi":
        state = "waiting_wifi"
      else:
        state = "downloading" if area_id == active else "queued"
      areas[area_id] = {"state": state, "total": progress.total, "done": progress.done, "failed": progress.failed}
    states, busy = {}, False
    for token, progress in self.states.items():
      if progress.finished:
        state = "incomplete" if progress.failed else "complete"
      elif self.no_space:
        state = "no_space"
      elif self.over_state_budget():
        state = "waiting_month"
      elif env.network != "wifi" or env.onroad:
        state = "waiting_wifi"
      else:
        state, busy = "queued" if busy or active is not None or not env.token else "downloading", True
      states[token] = {"state": state, "total": progress.total, "done": progress.done, "failed": progress.failed}
    route_total = len(self.route_plan)
    self.state.write_status({
      "version": 1, "heartbeat": self.wall(), "network": env.network, "hasKey": bool(env.token),
      "failure": self.fetcher.failure, "noSpace": self.no_space, "areas": areas, "states": states,
      "lanes": self.keeper.status(),
      "route": {"total": route_total, "done": self.route_index} if route_total else None,
      "bytes": dict(self.sizes), "limits": {"saved": SAVED_MAX_BYTES, "driven": DRIVEN_MAX_BYTES, "cache": CACHE_MAX_BYTES},
      "usage": self.usage.snapshot(),
    })


def _state_maps_root() -> Path | None:
  if not os.path.isdir("/data/media/0"):
    return None
  from openpilot.starpilot.maps.storage import offline_root
  return offline_root()


# ---------------------------------------------------------------- process

def _map_enabled() -> bool:
  from openpilot.starpilot.system.starport.projection_layout import DOCUMENT_PATH
  from openpilot.starpilot.navigation.offline_roads import read_json
  document = read_json(Path(DOCUMENT_PATH), 1 << 16)
  try:
    return bool(document["widgets"]["nav_map"]["enabled"])
  except (TypeError, KeyError):
    return False


def _view_enabled() -> bool:
  """Whether the 3D view wants the map; where the car is parked matters even when the last drive did not show it."""
  from openpilot.starpilot.pine import settings
  choices = settings.read()
  return choices["enabled"] and choices["map"]


def _environment(sm, owner, map_enabled: bool, now_ns: int, view_enabled: bool = False) -> Environment:
  from openpilot.starpilot.navigation.runtime import location
  env = Environment(map_enabled=map_enabled, view_enabled=view_enabled)
  try:
    settings = owner.read()
    env.token = settings["token"]
    env.google_key = settings["googleKey"] if settings["mapProvider"] == "google" else ""
  except Exception:
    env.token = env.google_key = ""
  device = sm["deviceState"]
  if sm.valid["deviceState"] and sm.logMonoTime["deviceState"] > 0:
    kind = str(device.networkType)
    env.network = ("offline" if kind == "none" else
                   "wifi" if kind in ("wifi", "ethernet") and not device.networkMetered else "cellular")
    if phone_uplink_active():
      env.network = "cellular"
    env.onroad = bool(device.started)
  fix = location(sm, now_ns)
  if fix is not None:
    _, (longitude, latitude), _, bearing = fix
    env.position, env.bearing = (latitude, longitude), bearing
  try:
    from openpilot.starpilot.navigation.wire import navigation_state
    nav = navigation_state(sm["starpilotNavigation"]) if sm.valid["starpilotNavigation"] else None
    if (nav is not None and nav.enabled and nav.status == "guiding" and
        0 < nav.frameMonoTime <= now_ns <= nav.frameMonoTime + 3_000_000_000):
      env.route = [(point.latitude, point.longitude) for point in nav.route]
  except Exception:
    env.route = []
  return env


def main() -> None:
  from openpilot.cereal import messaging
  from openpilot.starpilot.navigation.owner import NavigationOwner
  try:
    os.nice(10)
  except OSError:
    pass
  daemon = TileDaemon()
  google = GoogleTiles()
  owner = NavigationOwner()
  from openpilot.starpilot.gps.source import GPS_SERVICES
  sm = messaging.SubMaster(["deviceState", *GPS_SERVICES])
  map_enabled, view_enabled, layout_checked = False, False, -math.inf
  while True:
    sm.update(0)
    now = time.monotonic()
    if now - layout_checked > LAYOUT_CHECK_S:
      layout_checked, map_enabled, view_enabled = now, _map_enabled(), _view_enabled()
    env = _environment(sm, owner, map_enabled, time.monotonic_ns(), view_enabled)
    daemon.plan(env)
    tidied = daemon.maintain()
    # The lane counts around the car, or around where it is parked: at most one file a round, some 0.5 s of work.
    more = daemon.keeper.step(env.position or daemon.parked_at, env.network, wanted=env.view_enabled, onroad=env.onroad)
    if tidied or more:
      give_back()  # both take tens of megabytes for a moment
    idle = False
    deadline = time.monotonic() + 0.9
    while time.monotonic() < deadline:
      wait = google.step(env.google_key, env.network != "offline")
      if wait is None:
        wait = daemon.step(env)
      if wait is None:
        idle = True
        break
      if wait > 0:
        time.sleep(min(wait, max(0.0, deadline - time.monotonic())))
    daemon.status(env)
    google.write_status()
    if idle:
      time.sleep(0.2 if more and not env.onroad else 1.0)


if __name__ == "__main__":
  main()
