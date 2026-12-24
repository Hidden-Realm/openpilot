"""Jetlink's big model takes over while the car is being steered, without a step in the steering.

Jetlink itself only swaps while nothing is in control. With always-on lane keep that moment never comes: lane
keep is armed for the whole drive, so a phone or computer that connects after it, or that fell behind once,
would never drive again. Here the big model may also take over during control, after a trial:

* it is sent every camera frame while the small model goes on driving, until its history is filled;
* its answers must arrive in time, frame after frame;
* it must want nearly the same steering (and, where openpilot does the speed, the same acceleration) as the
  small model for half a second, on a road that is not curving hard, outside a turn or lane change;
* what difference is left when it takes over fades out over a second and a half.

A trial that does not pass is ended and tried again later, and the small model never stops driving for it. When the
big model hands back during control, the small one starts from what was last asked of the steering in the same way.
Too many hand-backs in one drive end the trials for a while. With nothing in control Jetlink's own rule stays: the
big model takes over at once.

Everything here runs on modeld's frame thread, except where a method says otherwise.
"""
from __future__ import annotations

from collections import deque
import math
import time

from jetlink import protocol as P
from jetlink.openpilot import joining
from jetlink.openpilot.joining import BAD_OUTPUT, BEHIND, LOST, NOT_UP, JoiningModelState

RATE = 20  # frames a second
WARM = 3 * RATE  # frames before a big model may take over: enough to fill its history and prove its speed
WARM_MORE = 3 * RATE  # and this many more for each time in a row it had to hand back
PATIENCE = 8 * RATE  # frames a warm big model may go on disagreeing before the trial pauses
PAUSE = 8.0  # s without frames, which spares the comma; shorter than Jetlink's own keepalive
RECENT = 2 * RATE  # frames over which its speed is judged
LATE = 0.08  # share of those that may be late
SLOW = 36.0  # ms a frame may take on the big model's side: the cable adds about 10, and past 46 a frame is repeated
AGREE = RATE // 2  # frames in a row both models must agree
STEERING = 0.35  # m/s^2 across the car: the largest difference that counts as agreeing
SPEED = 0.6  # m/s^2 along it
CURVE = 1.6  # m/s^2 across the car above which the road curves too hard for a switch
SLOWEST = 5.0  # m/s: below it curvatures are compared as if at this speed
FADE = 3 * RATE // 2  # frames
FADE_MOST = 1.0  # m/s^2 of difference that is faded out when the big model hands back; the rest is taken at once
BACKLOG = 2  # frames without an answer after which a trial is over
FALLS = 5  # hand-backs during control after which the trials pause for longer
LONG_PAUSE = 600.0  # s
STALL = 0.02  # s a trial's part of a frame may take before its dropped frame is forgiven, as a switch's is
STALLS = 2  # so many of them; one more and the trial is what holds up the driving model, and ends


class _Warped:
  """The small model's own warp, which has already made this frame's picture: nothing is warped again."""

  def __init__(self, warp):
    self._warp = warp

  @property
  def output(self):
    return self._warp.output

  def start(self, *_args) -> None:
    pass

  def wait(self) -> None:
    self._warp.wait()


class _Trial:
  def __init__(self, big, warm: int):
    self.big, self.warm = big, warm
    self.warp = big.warp
    self.frames = 0
    self.sent = False  # the frame before this one went out
    self.late: deque[bool] = deque(maxlen=RECENT)
    self.agreed = 0
    self.asked: tuple | None = None  # what modeld asked the small model's action with, and that action
    self.gap = (0.0, 0.0)  # small minus big: m/s^2 across, m/s^2 along
    self.worst = 0.0
    self.ready = False
    self.stalls = 0

  def too_slow(self) -> bool:
    return len(self.late) == RECENT and sum(self.late) > LATE * RECENT


class SteadyJoiningModelState(JoiningModelState):
  def __init__(self, small, *args, speed_control=None, note=None, clock=time.monotonic, **kwargs):
    # before the base's threads start
    self._trial: _Trial | None = None
    self._resting = None  # a big model between two trials
    self._next_trial = 0.0
    self._falls: deque[float] = deque()
    self._fade: tuple[float, float] | None = None
    self._fade_left = 0
    self._last = (0.0, 0.0)  # the action modeld got last
    self._from: tuple[float, float] | None = None  # and what it was when the big model handed back
    self._speed_control = speed_control or (lambda: True)
    self._clock = clock
    self.trial_note = ""  # for the runtime record: why the small model still drives
    super().__init__(small, *args, **kwargs)

  # -- what modeld and the status read ---------------------------------------------

  @property
  def big_model_state(self) -> str:
    state = super().big_model_state
    waiting = self._trial is not None or self._resting is not None
    return 'ready' if waiting and state in ('joining', 'retrying') else state

  def get_action_from_model(self, outputs, prev_action, lat_action_t, long_action_t, v_ego):
    action = self._active.get_action_from_model(outputs, prev_action, lat_action_t, long_action_t, v_ego)
    trial = self._trial
    if trial is not None and self._active is self._small:
      trial.asked = (float(action.desiredCurvature), float(action.desiredAcceleration), prev_action, lat_action_t, long_action_t, float(v_ego))
    across = max(v_ego, SLOWEST) ** 2
    if self._from is not None:
      gaps = (self._from[0] - action.desiredCurvature) * across, self._from[1] - action.desiredAcceleration
      if all(math.isfinite(gap) for gap in gaps):
        self._fade, self._fade_left = (min(max(gaps[0], -FADE_MOST), FADE_MOST), min(max(gaps[1], -FADE_MOST), FADE_MOST)), FADE
      self._from = None
    if self._fade is not None:
      part = self._fade_left / FADE
      action.desiredCurvature = float(action.desiredCurvature + part * self._fade[0] / across)
      action.desiredAcceleration = float(action.desiredAcceleration + part * self._fade[1])
      self._fade_left -= 1
      if self._fade_left <= 0:
        self._fade = None
    self._last = float(action.desiredCurvature), float(action.desiredAcceleration)
    return action

  # -- the frame path ----------------------------------------------------------------

  def run(self, bufs, transforms, inputs, after_enqueue=None):
    result = super().run(bufs, transforms, inputs, after_enqueue)
    if self._active is self._small:
      began = self._clock()
      self._try_out(bufs, transforms, inputs)
      if (took := self._clock() - began) > STALL:
        self._stalled(took)
    return result

  def _stalled(self, took: float) -> None:
    """The trial made this frame late. Its own dropped frame must not read as the driving model lagging, and it may not go on doing so."""
    self._handovers += 1
    self._log.warning("jetlink: the trial took %.0f ms of a frame", took * 1000)
    if (trial := self._trial) is not None:
      trial.stalls += 1
      if trial.stalls > STALLS:
        self._give_up(trial, BEHIND)

  def _maybe_swap(self) -> None:
    trial = self._trial
    if trial is not None:
      if trial.ready or not self._in_control:
        self._take_over(trial.big, trial.gap if self._in_control else None)
      return
    if self._resting is not None:
      if not self._in_control and (big := self._rested()) is not None:
        self._take_over(big, None)
      return
    super()._maybe_swap()

  def _take_over(self, big, gap: tuple[float, float] | None) -> None:
    trial, self._trial, self._resting = self._trial, None, None
    if trial is not None:
      big.warp = trial.warp
      self._log.warning("jetlink: the large model takes over after %d frames beside the small one, %s", trial.frames,
                        f"{abs(trial.gap[0]):.2f} m/s^2 apart in steering" if gap is not None else "nothing in control")
    big.lat_delay = getattr(self._small, 'lat_delay', big.lat_delay)
    self._fade, self._fade_left = gap, FADE if gap is not None else 0
    self._from = None
    self.trial_note = ""
    self._big = big
    self._joined_at = time.monotonic()
    self._handovers += 1
    self._active = big

  def _demote(self, why: str) -> None:
    self._fade = None
    # a bad answer is nothing to start from
    self._from = self._last if self._in_control and why != BAD_OUTPUT else None
    if self._in_control:
      now = self._clock()
      self._falls.append(now)
      while self._falls and now - self._falls[0] > LONG_PAUSE:
        self._falls.popleft()
      if len(self._falls) >= FALLS:
        self._falls.clear()
        self._next_trial = now + LONG_PAUSE
        self._log.warning("jetlink: %d hand-backs while steering; no more switches while steering for %.0f min", FALLS, LONG_PAUSE / 60)
    super()._demote(why)
    self.trial_note = "Big model fell behind" if why == BEHIND else "Connection lost" if why == LOST else "Big model gave a bad answer"

  # -- the trial ---------------------------------------------------------------------

  def _try_out(self, bufs, transforms, inputs) -> None:
    if self._trial is None and not self._begin():
      return
    trial = self._trial
    try:
      self._step(trial, bufs, transforms, inputs)
    except Exception as error:
      self._log.exception("jetlink: the trial beside the small model failed")
      self._give_up(trial, BAD_OUTPUT if isinstance(error, P.NotFinite) else LOST)
      return
    if trial.too_slow():
      self._log.warning("jetlink: %d of %d trial frames were late; the small model goes on driving", sum(trial.late), RECENT)
      self._give_up(trial, BEHIND)
    elif trial.frames > trial.warm + PATIENCE and not trial.ready:
      self._log.warning("jetlink: the two models disagree by up to %.2f m/s^2; the next trial is in %.0f s", trial.worst, PAUSE)
      trial.big.warp = trial.warp
      self._trial, self._resting = None, trial.big
      self._next_trial = self._clock() + PAUSE

  def _begin(self) -> bool:
    """The big model a finished join left, or one that has rested, is sent frames from here on."""
    if not self._in_control or self._small_frames < joining.SMALL_WARMUP_FRAMES or self._clock() < self._next_trial:
      return False
    if self._resting is not None:
      if (big := self._rested()) is None:
        return False
    else:
      if self._joined is None:
        return False
      with self._lock:
        joined, self._joined = self._joined, None
        if joined is not None:
          self._available = False
      if joined is None:
        return False
      client, spec = joined
      try:
        big = self._build(client, spec)
      except Exception:
        self._log.exception("jetlink: could not bring up the large model, staying small")
        with self._lock:
          self._retired = (client, NOT_UP)
        self._back_off()
        return False
    self._trial = _Trial(big, WARM + WARM_MORE * min(self._failures, 4))
    if getattr(big.warp, 'made_by_small', False):
      big.warp = _Warped(big.warp)
    self.trial_note = "Checking the big model"
    self._log.warning("jetlink: the large model runs beside the small one for at least %.0f s", self._trial.warm / RATE)
    return True

  def _rested(self):
    """The big model after a pause: its history, and the proof of its speed, start over. None if its link has died."""
    big, self._resting = self._resting, None
    client = big.client
    try:
      client.drain()
    except Exception:
      self._log.warning("jetlink: the link died between two trials")
      self._drops += 1
      with self._lock:
        self._retired = (big, LOST)
      self._back_off()
      return None
    client._in_flight.clear()  # seconds old: not coming any more
    client.last_output = None
    big._need_reset = True
    big._frame_id = 0
    return big

  def _step(self, trial: _Trial, bufs, transforms, inputs) -> None:
    big = trial.big
    if trial.sent:
      big.client.drain()
      if big.client.unanswered > BACKLOG:
        trial.late.extend([True] * RECENT)
        return
      late = big.client.unanswered > 0
      trial.late.append(late or big.client.last_timings[2] > SLOW * 1000)
      if late or trial.frames < trial.warm - AGREE:
        trial.agreed = 0
      else:
        self._compare(trial, inputs)
    big.lat_delay = getattr(self._small, 'lat_delay', big.lat_delay)
    trial.asked = None
    big.prepare(bufs, transforms, inputs)
    big.send()
    trial.sent = True
    trial.frames += 1
    trial.ready = trial.frames > trial.warm and trial.agreed >= AGREE and not trial.too_slow()

  def _compare(self, trial: _Trial, inputs) -> None:
    """The answer to the last frame against what the small model wanted on that same frame."""
    if trial.asked is None:  # modeld published nothing for it
      trial.agreed = 0
      return
    curvature, acceleration, before, lat_t, long_t, speed = trial.asked
    big = trial.big
    action = big.get_action_from_model(big._outputs(big.client.last_output), before, lat_t, long_t, speed)
    across = max(speed, SLOWEST) ** 2
    gap = ((curvature - float(action.desiredCurvature)) * across, acceleration - float(action.desiredAcceleration))
    if not all(math.isfinite(value) for value in gap):
      raise P.NotFinite("the large model's action is not finite")
    trial.worst = max(trial.worst * 0.98, abs(gap[0]))
    alike = abs(gap[0]) <= STEERING and (abs(gap[1]) <= SPEED or not self._speed_control())
    calm = abs(curvature) * speed ** 2 <= CURVE and not self._turning(inputs)
    trial.agreed = trial.agreed + 1 if alike and calm else 0
    trial.gap = gap
    if trial.frames > trial.warm:
      self.trial_note = "" if alike and calm else "Waiting for a calmer stretch" if not calm else "The two models disagree"

  @staticmethod
  def _turning(inputs) -> bool:
    desire = next((inputs[name] for name in inputs if name.startswith('desire')), None)
    return desire is not None and bool((desire[1:] > 0).any())

  def _give_up(self, trial: _Trial, why: str) -> None:
    """The big model of a failed trial is let go of as one that drove would be; the small model never stopped."""
    self._trial = None
    trial.big.warp = trial.warp
    if why in joining.LAGS:
      self._lags += 1
    else:
      self._drops += 1
    with self._lock:
      self._retired = (trial.big, why)
    self._next_trial = max(self._next_trial, self._clock() + PAUSE)
    self.trial_note = "Big model too slow" if why == BEHIND else "Connection lost" if why == LOST else "Big model gave a bad answer"
    self._back_off()

  # -- the other threads ----------------------------------------------------------------

  def _runtime(self, pid: int, names: dict, kinds: dict, stopping: bool) -> dict:
    """On the record's own thread."""
    return {**super()._runtime(pid, names, kinds, stopping), 'note': self.trial_note}

  def close(self) -> None:
    trial, self._trial = self._trial, None
    waiting = [big for big in (trial.big if trial is not None else None, self._resting) if big is not None]
    self._resting = None
    super().close()
    for big in waiting:
      self._leave(big, P.LEAVE_STOPPED)
      big.close()
