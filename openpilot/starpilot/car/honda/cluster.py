import math

import numpy as np

from opendbc.can import CANPacker, CANParser
from opendbc.car import Bus
from opendbc.car.honda import hud_objects, lane_path
from opendbc.car.honda.cluster_profile import CLUSTER_ADDRESSES, CLUSTER_KEY, cluster_supported, cluster_word, integra_manual
from opendbc.car.honda.values import CAR, DBC
from openpilot.cereal import messaging
from openpilot.common.swaglog import cloudlog
from openpilot.starpilot.storage import starpilot_storage_root


CAMERA_TIMEOUT_NS = 1_000_000_000
DEFAULT_ON_MARKER = 'integra-dash-default'


def default_on(cp, params):
  """Turn the dash drawing on once for a manual Integra; after that the driver's own choice stands.

  Its factory lane keep is kept off, and without it the camera sends an empty road.
  """
  if not integra_manual(cp) or cp.openpilotLongitudinalControl or not cluster_supported(cp):
    return
  marker = starpilot_storage_root() / DEFAULT_ON_MARKER
  try:
    if marker.exists():
      return
    marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    marker.touch()  # first, so a failed save can never undo a later choice
    params.put_bool(CLUSTER_KEY, True, block=True)
  except OSError:
    cloudlog.exception("Could not turn on the Integra dash drawing")


def configure(cp, params, is_release, camera_fingerprint=None):
  if not is_release:
    default_on(cp, params)
  if is_release or not cluster_supported(cp) or not params.get_bool(CLUSTER_KEY):
    return None
  word = cluster_word(cp)
  if (word & 1 or cp.carFingerprint == CAR.ACURA_INTEGRA) and not all(
      (camera_fingerprint or {}).get(address) == 8 for address in CLUSTER_ADDRESSES):
    return None
  cluster = CivicCluster(DBC[cp.carFingerprint][Bus.pt], camera_objects=integra_manual(cp), stock_acc=bool(cp.pcmCruise))
  cp.safetyConfigs[0].safetyParam = word
  return cluster


class CivicCluster:
  def __init__(self, dbc, *, camera_objects=False, stock_acc=False):
    self.socket = messaging.sub_sock('modelV2', conflate=True)
    self.packer = CANPacker(dbc)
    self.fitter = lane_path.LanePathFitter()
    self.author = hud_objects.HudObjectAuthor()
    self.sample = None
    self.frame = 0
    self.dash = self.fitter.update(None, 0., 0.)
    self.lane_sample = None
    self.stock_acc = stock_acc
    # Vehicles the factory camera sees: nothing else in the car knows about traffic beside it.
    self.camera = CANParser(dbc, [('HUD_OBJECTS', 0)], 2) if camera_objects else None
    self.tracker = hud_objects.HudObjectTracker()
    self.camera_ns = 0

  def observe(self, can_list):
    """Follow the factory camera's own vehicle list. The panda no longer forwards it, so this passes it on."""
    if self.camera is None:
      return
    if self.camera.update(can_list):
      self.camera_ns = max((stamp for stamp, _ in can_list), default=self.camera_ns)
    self.tracker.update(self.camera)

  def camera_tracks(self, now_ns):
    if self.camera is None or not 0 <= now_ns - self.camera_ns <= CAMERA_TIMEOUT_NS:
      return None
    return self.tracker.snapshot()

  def update(self, cs, cc, now_ns):
    sample = messaging.recv_one_or_none(self.socket)
    if sample is not None:
      self.sample = sample
    if not cs.canValid or cs.canTimeout:
      self.sample = None
      return []
    if (self.frame % 2) != 0:
      self.frame += 1
      return []

    model = None
    if (self.sample is not None and self.sample.valid and
        0 <= now_ns - self.sample.logMonoTime <= 200_000_000 and
        (cc.latActive or cc.longActive) and not (cs.steerFaultPermanent or cs.accFaulted) and math.isfinite(cs.vEgo)):
      model = self.sample.modelV2
    # Without openpilot longitudinal there is no planned lead; the model's own confidence decides.
    lead_shown = cc.longActive and cc.hudControl.leadVisible or self.stock_acc and cc.latActive
    lead_model = model if model is not None and lead_shown else None
    if lead_model is not None and len(lead_model.leadsV3):
      lead_data = lead_model.leadsV3[0]
      if not (len(lead_data.x) and len(lead_data.y) and len(lead_data.v) and
              all(math.isfinite(x) for x in (lead_data.x[0], lead_data.y[0], lead_data.v[0], lead_data.prob))):
        lead_model = None
    lead = hud_objects.lead_from_model(lead_model, cs.vEgo)
    lane_sample = self.sample if model is not None and cc.latActive and not cs.steerFaultTemporary else None
    if lane_sample is not self.lane_sample:
      lane_model = model if lane_sample is not None else None
      if lane_model is not None and len(lane_model.laneLines) >= 3:
        left, right = lane_model.laneLines[1], lane_model.laneLines[2]
        if not (len(left.x) == len(left.y) == len(right.y) == 33 and
                all(np.isfinite(values).all() for values in (left.x, left.y, right.y)) and
                np.all(np.diff(left.x) > 0.)):
          lane_model = None
      self.dash = self.fitter.update(lane_model, cs.vEgo, lead.dRel if lead.status else 0.)
      self.lane_sample = lane_sample
    mux = lane_path.MUX_CYCLE[(self.frame // 2) % len(lane_path.MUX_CYCLE)]
    tracks = self.camera_tracks(now_ns)
    objects = self.author.create(self.packer, 0, lead, tracks, mux, now_ns * 1e-9)
    if self.stock_acc and tracks is not None and any(track.valid and track.is_lead_car for track in tracks):
      # The factory camera follows this lead itself, so show its lead rather than the model's.
      objects = hud_objects.forward_hud_object(self.packer, 0, mux, tracks)
    frames = [lane_path.create_lane_path(self.packer, 0, self.dash.offsets, mux), objects]
    if self.frame % 20 == 0:
      frames.append(lane_path.create_lkas_hud_2(self.packer, 0, (self.frame // 20 - 1) % 4,
                                               self.dash.reach, 0, self.dash.left_line, self.dash.right_line))
    self.frame += 1
    return frames
