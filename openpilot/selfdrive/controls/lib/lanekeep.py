from collections import deque
from enum import IntEnum
import math
import numpy as np

from openpilot.common.constants import CV

DT_CTRL = 0.01


class LaneKeepAlert(IntEnum):
  NONE = 0
  KEEP_HANDS_ON_WHEEL = 1
  EMERGENCY_DEPARTURE = 2
  KEEP_HANDS_ON_WHEEL_CHIME = 3


# Default Subaru angle-steering vehicle geometry
DEFAULT_VEHICLE_HALF_WIDTH = 0.92  # meters (centerline to outer edge of tire)
DEFAULT_CAMERA_OFFSET = 0.04       # meters

# Painted-Line Trigger Thresholds (close to painted line, matching EyeSight onset)
STANDARD_LINE_MARGIN_M = 0.02
STANDARD_TTC_PROX_M = 0.04
STANDARD_TTC_THRESH_S = 0.55
# Single-Line Trigger Thresholds (reduced sensitivity when only one painted line is visible)
SINGLE_LINE_MARGIN_M = -0.05
SINGLE_LINE_TTC_PROX_M = 0.02
POS_CONFIRM_TIME_S = 0.06
POS_IMMEDIATE_CROSS_M = 0.04
TRIGGER_LINE_PROB_MIN = 0.65
SUSTAIN_LINE_PROB_MIN = 0.45
TRIGGER_LINE_STD_MAX = 0.16
SUSTAIN_LINE_STD_MAX = 0.25
MIN_VALID_LANE_WIDTH_M = 2.45
PINCH_HALF_CLEARANCE_MARGIN_M = 0.18
PINCH_TTC_CLEARANCE_MARGIN_M = 0.10
ROAD_EDGE_MAX_STD = 0.45
UNMARKED_EDGE_BUFFER_M = 0.25
DEFAULT_GRADIENT_WIDTH = 0.30

# Dynamics and Acceleration Limits
MAX_LAT_ACCEL = 0.40                       # m/s^2 gentle boundary-parallel arrest ceiling
OVERRIDE_TORQUE_THRESHOLD = 0.5            # Nm (used only when torque_unit_nm=True)
OVERRIDE_OPPOSING_CAN_TORQUE = 175.0       # Raw CAN torque opposing the nudge (above passive hand drag)
OVERRIDE_ASSISTING_CAN_TORQUE = 65.0       # Delta CAN torque steering with the nudge / inward recovery
OVERRIDE_HOLD_CAN_TORQUE = 110.0           # Raw CAN torque keeping override cooldown latched
OVERRIDE_CONFIRM_TIME_S = 0.05             # 50 ms debounce for CAN torque override
OVERRIDE_COOLDOWN_S = 1.20                 # Latched cooldown after override to prevent ON-OFF-ON pulsing
MAX_CURVE_HOLD_BASE_TORQUE = 190.0         # Max pre-departure curve-holding CAN torque baseline
IDLE_TORQUE_TAU_S = 0.12                   # Smoothing time constant for pre-departure curve-holding torque
POST_ARREST_STRAIGHTEN_CAN_TORQUE = 95.0   # Deliberate opposing CAN torque releasing hold once drift stops
POST_ARREST_INWARD_CAN_TORQUE = 55.0       # Inward recovery delta CAN torque releasing hold immediately
POST_ARREST_CONFIRM_TIME_S = 0.04          # 40 ms debounce for post-arrest release
POST_ARREST_COOLDOWN_S = 0.50              # Brief cooldown after driver takes over from an arrested drift
INWARD_PAUSE_COOLDOWN_S = 0.35             # Brief anti-chatter cooldown after driver inward release
CORNERING_GATE_ANGLE_DEG = 20.0            # degrees (suppress assist at and above 20 deg of wheel turn)
POST_CORNERING_COOLDOWN_S = 1.5            # seconds to wait after unwinding below cornering angle gate
MAX_ENTRY_RECEDE_SPEED_MPS = 0.01          # do not start a fresh LKA episode if already receding faster than this
MAX_DEEP_ENTRY_RECEDE_SPEED_MPS = 0.04     # small vision-jitter tolerance when already deeply over line
LKA_MAX_INWARD_ACCEL_MPS2 = 0.30           # m/s^2 cap on inward guidance beyond entry anchor (Resting zone)
LKA_HANDS_OFF_MAX_LAT_ACCEL = 0.22         # m/s^2 soft rail cap when driver hands are off the wheel
LKA_PUSH_MAX_LAT_ACCEL = 0.46              # m/s^2 firm boundary resistance up to override when pushing outward
LKA_OUTSIDE_CURVE_MAX_LAT_ACCEL = 0.75     # m/s^2 one-way outside-curve rail ceiling when curving away from line
OUTSIDE_CURVE_RAIL_MIN_CURV = 0.0004       # 1/m minimum geometric bend before outside-curve rail engages
LKA_MAX_DELTA_CURV_ZONES = (0.0022, 0.0028, 0.0036)  # 1/m caps preventing 1/v^2 wheel-yank explosion at 15-25 mph
LKA_DEEP_CROSS_START_M = 0.10              # meters over boundary before progressive deep-departure boost starts
LKA_DEEP_CROSS_SPAN_M = 0.18               # crossing depth where deep-departure boost reaches full strength
LKA_DEEP_CROSS_ACCEL_BONUS = 0.18          # m/s^2 extra inward assist when deeply outside line & drifting out
LKA_DEEP_CROSS_CURV_BONUS = 0.0010         # 1/m extra curvature cap headroom during deep outward departure
LKA_TORQUE_ZONE_HANDS_OFF = 25.0           # CAN opposing torque ceiling for Zone 1 (Hands-Off)
LKA_TORQUE_ZONE_RESTING = 85.0             # CAN opposing torque midpoint for Zone 2 (Resting Hands)
LKA_TORQUE_ZONE_PUSH = 165.0               # CAN opposing torque ceiling for Zone 3 (Pushing Over Line)
LKA_OPPOSING_TORQUE_TAU_S = 0.12           # EMA time constant on opposing driver torque for adaptive gains
LKA_KP_LAT_ZONES = (0.65, 0.90, 1.35)      # s^-2 boundary position gain (Hands-Off / Resting / Push)
LKA_KD_OUT_ZONES = (0.75, 0.95, 1.25)      # s^-1 gentle outward closing-speed damping (d_dot < 0)
LKA_KD_IN_LAT = 1.50                       # s^-1 strong inward receding damping (d_dot >= 0) preventing bounce
LKA_KD_LAT_ZONES = LKA_KD_OUT_ZONES        # Alias preserved for external callers
LKA_RAIL_HOLD_MIN_LAT_ACCEL = 0.04         # m/s^2 feather-light floor inside boundary for steady line-riding
LKA_RECEDE_TAPER_END_MPS = 0.08            # m/s receding speed where inward guidance finishes tapering to anchor
LKA_RECEDE_RELEASE_SPEED_MPS = 0.07        # m/s sustained inward speed confirming departure is reversed (hands-on)
LKA_RECEDE_RELEASE_CONFIRM_S = 0.14        # seconds of sustained inward receding before crisp release (hands-on)
LKA_RECEDE_RELEASE_PROGRESS_M = 0.03       # meters recovered from episode min-d to reject 20 Hz vision jitter
LKA_HANDS_OFF_RECEDE_RELEASE_SPEED_MPS = 0.13   # higher inward threshold hands-off so boundary riding stays active
LKA_HANDS_OFF_RECEDE_RELEASE_CONFIRM_S = 0.18   # confirmation window before dropping hands-off boundary ride
LKA_HANDS_OFF_RECEDE_RELEASE_PROGRESS_M = 0.05  # recovery distance required to exit hands-off boundary ride
LKA_RECEDE_RELEASE_MAX_OUTSIDE_M = 0.12    # do not drop LKA recede release while still > 12cm outside line
LKA_RECEDE_RELEASE_COOLDOWN_S = 1.0        # anti-chatter hold while gliding back inside lane
LKA_RECEDE_RELEASE_MIN_COOLDOWN_S = 0.25   # minimum debounce before a fresh outward re-drift can re-trigger
LKA_RECEDE_REDRIFT_SPEED_MPS = -0.08       # outward closing speed that breaks recede-release hold early
BSD_OVERRIDE_OPPOSING_CAN_TORQUE = 245.0   # raised override threshold when departing toward an occupied blind spot
BSD_MAX_LAT_ACCEL = 0.60                   # m/s^2 blind-spot departure resistance ceiling
BSD_MAX_DELTA_CURV = 0.0045                # 1/m blind-spot delta curvature cap
BSD_KP_LAT = 1.75                          # s^-2 blind-spot boundary gain
BSD_KD_LAT = 2.00                          # s^-1 blind-spot damping gain
BSD_TAU_SMOOTH = 0.08                      # faster onset smoothing when departing toward an occupied blind spot
BSD_TTC_PROX_BONUS_M = 0.05                # earlier proximity trigger margin on an occupied blind-spot side
APEX_CUT_CURVATURE_THRESH = 0.0015         # 1/m (~667 m curve radius) before apex margin relaxation applies
APEX_CUT_BUFFER_M = 0.08                   # meters (inside-apex margin reduction without deep line cut)
APEX_ACTIVE_STEER_CURV_THRESH = 0.0025     # 1/m (radius < 400 m) active inside-apex suppression threshold
APEX_ACTIVE_STEER_CAN_TORQUE = 75.0        # CAN driver torque into turn suppressing non-BSD inside-apex LKA
POST_BLINKER_COOLDOWN_S = 2.0              # seconds to wait after turn signal auto-cancels

# Rolling 30-Second Anti-Lazy Hands-Off Timeout (5s visual / 10s bouncy chime / 15s lockout)
HANDS_OFF_WINDOW_S = 30.0
HANDS_OFF_WARN_S = 5.0
HANDS_OFF_CHIME_S = 10.0
HANDS_OFF_CHIME_GRACE_S = HANDS_OFF_CHIME_S - HANDS_OFF_WARN_S  # 5.0s grace after 5.0s warning = 10.0s chime
HANDS_OFF_LOCKOUT_S = 15.0
HANDS_OFF_GRACE_S = HANDS_OFF_LOCKOUT_S - HANDS_OFF_WARN_S  # 10.0s grace after 5.0s warning = 15.0s cutoff
HANDS_ON_IDLE_CAN_TORQUE = 85.0
HANDS_ON_ASSISTING_CAN_TORQUE = 115.0
HANDS_ON_CONFIRM_TIME_S = 0.12

# S-Curve & 20 Hz Vision Velocity Smoothing Filters
TAU_SMOOTH = 0.24
TAU_SMOOTH_SLOW = 0.28
TAU_SMOOTH_FAST = 0.09
CLOSING_SPEED_SLOW_MPS = 0.12
CLOSING_SPEED_FAST_MPS = 0.45
TAU_RELEASE = 0.08
TAU_OVERRIDE_RELEASE = 0.04
TAU_VEL = 0.16
MAX_D_DOT_MPS = 1.5
MIN_TTC_CLOSING_SPEED_MPS = 0.25
TTC_CONFIRM_TIME_S = 0.14
NUDGE_RELEASE_HYSTERESIS_M = 0.02
ACTIVE_CURVATURE_EPS = 1.0e-4
YELLOW_LINE_HOLD_S = 1.05
LANE_LINE_PROB_THRESHOLD = 0.55
LANE_LINE_PROB_OFF_THRESHOLD = 0.40
LANE_LINE_DISAPPEAR_TIME_S = 0.25
LANE_LINE_REAPPEAR_TIME_S = 1.0
INCH_TO_M = 0.0254
MAX_LINE_OFFSET_IN = 6.0


def _update_line_visibility(prev_vis: bool | None, timer: float, prob: float | bool, dt: float) -> tuple[bool, float]:
  """Apply confidence hysteresis and asymmetric debounce to lane line visibility."""
  val = (1.0 if prob else 0.0) if isinstance(prob, bool) else float(prob)
  if prev_vis is None:
    return val >= LANE_LINE_PROB_THRESHOLD, 0.0
  if prev_vis:
    if val < LANE_LINE_PROB_OFF_THRESHOLD:
      timer += max(0.0, dt)
      if timer >= LANE_LINE_DISAPPEAR_TIME_S - 1e-6:
        return False, 0.0
      return True, timer
    return True, 0.0
  if val >= LANE_LINE_PROB_THRESHOLD:
    timer += max(0.0, dt)
    if timer >= LANE_LINE_REAPPEAR_TIME_S - 1e-6:
      return True, 0.0
    return False, timer
  return False, 0.0


def _update_recede_cooldown(
  cooldown: float, elapsed: float, line_visible: bool, d: float, d_thresh: float, d_dot: float, dt: float
) -> tuple[float, float]:
  """Hold post-recede anti-chatter cooldown until safely back inside lane or actively re-drifting outward."""
  if cooldown <= 0.0:
    return 0.0, 0.0
  elapsed += dt
  if (
    not line_visible or
    d > d_thresh + 0.05 or
    (elapsed >= LKA_RECEDE_RELEASE_MIN_COOLDOWN_S and d_dot < LKA_RECEDE_REDRIFT_SPEED_MPS)
  ):
    return 0.0, 0.0
  return max(0.0, cooldown - dt), elapsed


def _estimate_road_curvature(model_v2, left_line_visible: bool, right_line_visible: bool) -> float:
  """Estimate geometric road curvature (1/m, +right / -left) from visible laneLines."""
  lane_lines = getattr(model_v2, "laneLines", ())
  curvatures = []
  for idx, vis in ((1, left_line_visible), (2, right_line_visible)):
    if not vis or len(lane_lines) <= idx:
      continue
    line = lane_lines[idx]
    xs = getattr(line, "x", ())
    ys = getattr(line, "y", ())
    n_pts = min(len(xs), len(ys))
    if n_pts < 3:
      continue
    x_min = 2.0 if len(xs) >= 8 else 0.0
    pts = []
    for i in range(n_pts):
      x = float(xs[i])
      y = float(ys[i])
      if math.isfinite(x) and math.isfinite(y) and x_min <= x <= 35.0:
        pts.append((x, y))
    if len(pts) < 3:
      continue
    s0 = float(len(pts))
    s1 = sum(x for x, _ in pts)
    s2 = sum(x * x for x, _ in pts)
    s3 = sum(x * x * x for x, _ in pts)
    s4 = sum(x * x * x * x for x, _ in pts)
    t0 = sum(y for _, y in pts)
    t1 = sum(x * y for x, y in pts)
    t2 = sum(x * x * y for x, y in pts)
    a_mat = np.array([[s0, s1, s2], [s1, s2, s3], [s2, s3, s4]], dtype=float)
    b_vec = np.array([t0, t1, t2], dtype=float)
    try:
      _, _, c2 = np.linalg.solve(a_mat, b_vec)
      curv = float(2.0 * c2)
      if math.isfinite(curv):
        curvatures.append(float(np.clip(curv, -0.02, 0.02)))
    except (ValueError, TypeError, np.linalg.LinAlgError):
      continue
  return float(sum(curvatures) / len(curvatures)) if curvatures else 0.0


def compute_lka_guided_curvature(
  current_curvature: float,
  anchor_curvature: float,
  lka_desired_curvature: float,
  d_dot: float,
  v_ego: float,
  nudge_right: bool,
  *,
  max_inward_accel: float = LKA_MAX_INWARD_ACCEL_MPS2,
  lka_peak_curvature: float | None = None,
  road_curvature: float = 0.0,
  d_err: float = 0.0,
) -> tuple[float, float]:
  """Compute strictly one-way, entry-anchored inward LKA curvature that unwinds its own added angle.

  Returns (guided_curvature, updated_anchor_curvature):
  - anchor tracks outward steering downward (min in inward coords) so push stays bounded,
    and never climbs inward as LKA steers (preventing cross-lane ratcheting).
  - outside-curve rail supports gentle outward-line holding strictly in the inward direction
    when geometric road_curvature curves away from the touched boundary, blending smoothly
    from anchor_in without snapping across zero.
  - LKA holds or adds steering while still outside the boundary (d_err > 0.02 and d_dot <= 0.05),
    unwinds smoothly back toward rail_base_in once recovering, and never pulls outward
    against additional inward steering applied by the driver (cur_in > lka_peak_in).
  """
  sign = 1.0 if nudge_right else -1.0
  v2_eff = max(float(v_ego) * float(v_ego), 25.0)
  max_inward_push = max(0.0, float(max_inward_accel)) / v2_eff

  cur_in = sign * float(current_curvature)
  anchor_in = min(sign * float(anchor_curvature), cur_in)

  road_in = max(0.0, sign * float(road_curvature))
  max_curve_rail = LKA_OUTSIDE_CURVE_MAX_LAT_ACCEL / v2_eff
  curve_blend = float(np.clip(float(d_err) / 0.08, 0.0, 1.0)) if d_err > 0.0 else 0.0
  curve_target_in = min(road_in, max_curve_rail)
  if road_in >= OUTSIDE_CURVE_RAIL_MIN_CURV and curve_target_in > anchor_in and curve_blend > 0.0:
    rail_base_in = anchor_in + curve_blend * min(curve_target_in - anchor_in, max_curve_rail)
  else:
    rail_base_in = anchor_in

  if d_dot > 0.0 and d_err <= 0.02:
    taper = max(0.0, 1.0 - float(d_dot) / LKA_RECEDE_TAPER_END_MPS)
  else:
    taper = 1.0
  lka_inward = max(0.0, sign * float(lka_desired_curvature))
  inward_push = min(max_inward_push, lka_inward * taper)
  desired_in = rail_base_in + inward_push

  peak_in = anchor_in if lka_peak_curvature is None else max(anchor_in, sign * float(lka_peak_curvature))
  if cur_in > peak_in + 1e-4:
    cmd_in = max(cur_in, desired_in)
  elif d_err > 0.02 and d_dot <= 0.05:
    cmd_in = max(cur_in, desired_in)
  else:
    cmd_in = desired_in
  return float(sign * cmd_in), float(sign * anchor_in)


class LaneKeepController:
  def __init__(self, half_width: float = DEFAULT_VEHICLE_HALF_WIDTH, camera_offset: float = DEFAULT_CAMERA_OFFSET):
    self.w_half = half_width
    self.camera_offset = camera_offset

    # State variables
    self.active = False
    self.nudge_active = False
    self.desired_curvature = 0.0
    self.desired_lat_accel = 0.0
    self.left_line_state = 0   # 0: Off, 1: White, 3: Amber
    self.right_line_state = 0  # 0: Off, 1: White, 3: Amber
    self.alert = LaneKeepAlert.NONE

    # UI Feedback properties
    self.gradient_opacity = 0.0
    self.gradient_width = DEFAULT_GRADIENT_WIDTH

    # Internal tracking
    self._prev_curvature = 0.0
    self._prev_d_left = None
    self._prev_d_right = None
    self._d_dot_left = 0.0
    self._d_dot_right = 0.0
    self._dt_since_model = 0.0
    self._ttc_left_timer = 0.0
    self._ttc_right_timer = 0.0
    self._pos_left_timer = 0.0
    self._pos_right_timer = 0.0
    self.road_curvature = 0.0
    self._override_confirm_timer = 0.0
    self._straighten_confirm_timer = 0.0
    self._inward_confirm_timer = 0.0
    self._override_cooldown_left = 0.0
    self._override_cooldown_right = 0.0
    self._left_yellow_hold = 0.0
    self._right_yellow_hold = 0.0
    self._nudge_side = None
    self._episode_timer = 0.0
    self._recede_confirm_timer = 0.0
    self._episode_min_d: float | None = None
    self._recede_cooldown_left = 0.0
    self._recede_cooldown_right = 0.0
    self._recede_elapsed_left = 0.0
    self._recede_elapsed_right = 0.0
    self._window_samples: deque[tuple[float, float]] = deque()
    self._window_total_dt = 0.0
    self._window_active_dt = 0.0
    self._hands_off_warned = False
    self._hands_off_grace_timer = 0.0
    self._hands_on_confirm_timer = 0.0
    self._lockout = False
    self._blinker_cooldown_left = 0.0
    self._blinker_cooldown_right = 0.0
    self._cornering_cooldown = 0.0
    self._speed_armed = False
    self._left_line_vis: bool | None = None
    self._right_line_vis: bool | None = None
    self._left_line_on_timer = 0.0
    self._right_line_on_timer = 0.0
    self._idle_torque = 0.0
    self._prev_candidate_side: str | None = None
    self.assist_torque_baseline = 0.0
    self._opposing_torque_filt = 0.0
    self.inward_accel_cap = LKA_MAX_INWARD_ACCEL_MPS2
    self.active_d_err = 0.0
    self.bsd_escalation_active = False

  def _clear_hands_off_tracking(self):
    self._window_samples.clear()
    self._window_total_dt = 0.0
    self._window_active_dt = 0.0
    self._hands_off_warned = False
    self._hands_off_grace_timer = 0.0
    self._hands_on_confirm_timer = 0.0
    self._lockout = False

  def _record_window_sample(self, dt: float, active_dt: float):
    step_dt = max(0.0, float(dt))
    act_dt = max(0.0, float(active_dt))
    if step_dt <= 0.0:
      return
    self._window_samples.append((step_dt, act_dt))
    self._window_total_dt += step_dt
    self._window_active_dt += act_dt

    while self._window_samples and self._window_total_dt > HANDS_OFF_WINDOW_S + 1e-9:
      excess = self._window_total_dt - HANDS_OFF_WINDOW_S
      old_dt, old_act = self._window_samples[0]
      if old_dt <= excess + 1e-9:
        self._window_samples.popleft()
        self._window_total_dt -= old_dt
        self._window_active_dt -= old_act
      else:
        frac = excess / old_dt
        trim_act = old_act * frac
        self._window_samples[0] = (old_dt - excess, old_act - trim_act)
        self._window_total_dt -= excess
        self._window_active_dt -= trim_act
        break

    if self._window_active_dt < 1e-9:
      self._window_active_dt = 0.0

  def reset(self, full: bool = False):
    self.active = False
    self.nudge_active = False
    self.desired_curvature = 0.0
    self.desired_lat_accel = 0.0
    self.left_line_state = 0
    self.right_line_state = 0
    self.alert = LaneKeepAlert.NONE
    self.gradient_opacity = 0.0
    self.gradient_width = DEFAULT_GRADIENT_WIDTH
    self._prev_curvature = 0.0
    self._prev_d_left = None
    self._prev_d_right = None
    self._d_dot_left = 0.0
    self._d_dot_right = 0.0
    self._dt_since_model = 0.0
    self._ttc_left_timer = 0.0
    self._ttc_right_timer = 0.0
    self._pos_left_timer = 0.0
    self._pos_right_timer = 0.0
    self.road_curvature = 0.0
    self._override_confirm_timer = 0.0
    self._straighten_confirm_timer = 0.0
    self._inward_confirm_timer = 0.0
    self._override_cooldown_left = 0.0
    self._override_cooldown_right = 0.0
    self._left_yellow_hold = 0.0
    self._right_yellow_hold = 0.0
    self._nudge_side = None
    self._episode_timer = 0.0
    self._recede_confirm_timer = 0.0
    self._episode_min_d: float | None = None
    self._recede_cooldown_left = 0.0
    self._recede_cooldown_right = 0.0
    self._recede_elapsed_left = 0.0
    self._recede_elapsed_right = 0.0
    self._clear_hands_off_tracking()
    if full:
      self._speed_armed = False
      self._blinker_cooldown_left = 0.0
      self._blinker_cooldown_right = 0.0
      self._cornering_cooldown = 0.0
      self._left_line_vis = None
      self._right_line_vis = None
      self._left_line_on_timer = 0.0
      self._right_line_on_timer = 0.0
    self._idle_torque = 0.0
    self._prev_candidate_side = None
    self.assist_torque_baseline = 0.0
    self._opposing_torque_filt = 0.0
    self.inward_accel_cap = LKA_MAX_INWARD_ACCEL_MPS2
    self.active_d_err = 0.0
    self.bsd_escalation_active = False

  def update(
    self,
    model_v2,
    v_ego: float,
    steering_angle_deg: float,
    steering_torque: float,
    left_blinker: bool = False,
    right_blinker: bool = False,
    lat_active: bool = False,
    steering_pressed: bool = False,
    enabled: bool = True,
    min_activation_speed_mph: float = 25.0,
    line_offset_in: float = 0.0,
    dt: float = DT_CTRL,
    model_updated: bool = True,
    torque_unit_nm: bool = False,
    left_blindspot: bool = False,
    right_blindspot: bool = False,
  ):
    """
    Core painted-line Lane Keep Assist cycle executed at controls rate (100 Hz / DT_CTRL).
    Openpilot curvature sign convention:
      +curvature (> 0) = RIGHT turn (negative steeringAngleDeg)
      -curvature (< 0) = LEFT turn  (positive steeringAngleDeg)
    """
    # 1. Master enable check
    if not enabled:
      self.reset()
      return

    # 2. Hierarchy Check: If active centering (MADS/AOL) is driving, LKA yields full authority
    if lat_active:
      self.reset()
      return

    # 3. Operating Speed Window with Hysteresis
    v_activate = min_activation_speed_mph * CV.MPH_TO_MS
    v_deactivate = max(v_activate - (4.0 * CV.MPH_TO_MS), 12.0 * CV.MPH_TO_MS)

    if not self._speed_armed:
      if v_ego >= v_activate:
        self._speed_armed = True
    else:
      if v_ego < v_deactivate:
        self._speed_armed = False

    if not self._speed_armed:
      self.reset()
      return

    # 4. Turn Signal Handlers & Cooldown Timers (BSD keeps an occupied blind-spot side protected)
    any_blinker = bool(left_blinker or right_blinker)
    if any_blinker:
      self._blinker_cooldown_left = POST_BLINKER_COOLDOWN_S
      self._blinker_cooldown_right = POST_BLINKER_COOLDOWN_S
    else:
      if self._blinker_cooldown_left > 0.0:
        self._blinker_cooldown_left = max(0.0, self._blinker_cooldown_left - dt)
      if self._blinker_cooldown_right > 0.0:
        self._blinker_cooldown_right = max(0.0, self._blinker_cooldown_right - dt)
    blinker_suppressed = any_blinker or (self._blinker_cooldown_left > 0.0) or (self._blinker_cooldown_right > 0.0)
    left_blinker_suppressed = blinker_suppressed and not (bool(left_blinker) and bool(left_blindspot))
    right_blinker_suppressed = blinker_suppressed and not (bool(right_blinker) and bool(right_blindspot))
    all_blinkers_suppressed = left_blinker_suppressed and right_blinker_suppressed

    # 5. Cornering Suppression Gate (Physical wheel turned >= 20 deg + 1.5s unwind cooldown)
    if abs(steering_angle_deg) >= CORNERING_GATE_ANGLE_DEG:
      self._cornering_cooldown = POST_CORNERING_COOLDOWN_S
    elif self._cornering_cooldown > 0.0:
      self._cornering_cooldown = max(0.0, self._cornering_cooldown - dt)
    steer_suppressed = (abs(steering_angle_deg) >= CORNERING_GATE_ANGLE_DEG) or (self._cornering_cooldown > 0.0)

    # 6. Extract Painted Lane-Line & Road-Edge Vision Data
    left_prob = float(model_v2.laneLineProbs[1]) if len(model_v2.laneLineProbs) > 1 else 0.0
    right_prob = float(model_v2.laneLineProbs[2]) if len(model_v2.laneLineProbs) > 2 else 0.0
    lane_stds = getattr(model_v2, "laneLineStds", ())
    raw_left_std = float(lane_stds[1]) if len(lane_stds) > 1 else 0.0
    raw_right_std = float(lane_stds[2]) if len(lane_stds) > 2 else 0.0
    left_std = raw_left_std if math.isfinite(raw_left_std) and raw_left_std >= 0.0 else 0.0
    right_std = raw_right_std if math.isfinite(raw_right_std) and raw_right_std >= 0.0 else 0.0
    self._left_line_vis, self._left_line_on_timer = _update_line_visibility(
      self._left_line_vis, self._left_line_on_timer, left_prob, dt
    )
    self._right_line_vis, self._right_line_on_timer = _update_line_visibility(
      self._right_line_vis, self._right_line_on_timer, right_prob, dt
    )
    left_line_visible = bool(self._left_line_vis)
    right_line_visible = bool(self._right_line_vis)
    left_trigger_quality = (
      (left_prob >= SUSTAIN_LINE_PROB_MIN and left_std <= SUSTAIN_LINE_STD_MAX)
      if self._nudge_side == "left"
      else (left_prob >= TRIGGER_LINE_PROB_MIN and left_std <= TRIGGER_LINE_STD_MAX)
    )
    right_trigger_quality = (
      (right_prob >= SUSTAIN_LINE_PROB_MIN and right_std <= SUSTAIN_LINE_STD_MAX)
      if self._nudge_side == "right"
      else (right_prob >= TRIGGER_LINE_PROB_MIN and right_std <= TRIGGER_LINE_STD_MAX)
    )

    # 7. Painted-Line Thresholds (standard when both lines visible; reduced sensitivity on single-line roads)
    both_lines_visible = left_line_visible and right_line_visible
    offset_m = float(np.clip(line_offset_in, -MAX_LINE_OFFSET_IN, MAX_LINE_OFFSET_IN)) * INCH_TO_M
    d_thresh = (STANDARD_LINE_MARGIN_M if both_lines_visible else SINGLE_LINE_MARGIN_M) + offset_m
    ttc_line_prox = STANDARD_TTC_PROX_M if both_lines_visible else SINGLE_LINE_TTC_PROX_M
    ttc_thresh = STANDARD_TTC_THRESH_S
    self.gradient_width = DEFAULT_GRADIENT_WIDTH

    left_y = float(model_v2.laneLines[1].y[0]) if len(model_v2.laneLines) > 1 and len(model_v2.laneLines[1].y) > 0 else -1.8
    right_y = float(model_v2.laneLines[2].y[0]) if len(model_v2.laneLines) > 2 and len(model_v2.laneLines[2].y) > 0 else 1.8

    road_edges = getattr(model_v2, "roadEdges", ())
    road_edge_stds = getattr(model_v2, "roadEdgeStds", ())
    left_edge_visible = (
      len(road_edge_stds) > 0 and
      len(road_edges) > 0 and
      len(road_edges[0].y) > 0 and
      float(road_edge_stds[0]) <= ROAD_EDGE_MAX_STD
    )
    right_edge_visible = (
      len(road_edge_stds) > 1 and
      len(road_edges) > 1 and
      len(road_edges[1].y) > 0 and
      float(road_edge_stds[1]) <= ROAD_EDGE_MAX_STD
    )
    left_edge_y = float(road_edges[0].y[0]) if left_edge_visible else -1.8
    right_edge_y = float(road_edges[1].y[0]) if right_edge_visible else 1.8

    # Distance from tire outer edges to painted lane lines (and buffered physical road edges)
    d_left = -left_y - (self.w_half + self.camera_offset)
    d_right = right_y - (self.w_half - self.camera_offset)
    d_left_edge = -left_edge_y - (self.w_half + self.camera_offset) - UNMARKED_EDGE_BUFFER_M
    d_right_edge = right_edge_y - (self.w_half - self.camera_offset) - UNMARKED_EDGE_BUFFER_M

    # Lateral velocities updated strictly on 20 Hz modelV2 frames with EMA filtering
    # (prevents 5x derivative spikes from differentiating 20 Hz vision at 100 Hz DT_CTRL)
    self._dt_since_model += max(0.0, dt)
    if model_updated and self._dt_since_model > 0.0:
      dt_m = max(self._dt_since_model, 1e-3)
      self._dt_since_model = 0.0
      alpha_v = float(dt_m / (TAU_VEL + dt_m))

      if left_line_visible:
        if self._prev_d_left is not None:
          raw_dl = float(np.clip((d_left - self._prev_d_left) / dt_m, -MAX_D_DOT_MPS, MAX_D_DOT_MPS))
          self._d_dot_left = (1.0 - alpha_v) * self._d_dot_left + alpha_v * raw_dl
        self._prev_d_left = d_left
      else:
        self._prev_d_left = None
        self._d_dot_left = 0.0

      if right_line_visible:
        if self._prev_d_right is not None:
          raw_dr = float(np.clip((d_right - self._prev_d_right) / dt_m, -MAX_D_DOT_MPS, MAX_D_DOT_MPS))
          self._d_dot_right = (1.0 - alpha_v) * self._d_dot_right + alpha_v * raw_dr
        self._prev_d_right = d_right
      else:
        self._prev_d_right = None
        self._d_dot_right = 0.0

      self.road_curvature = _estimate_road_curvature(model_v2, left_line_visible, right_line_visible)

    if all_blinkers_suppressed:
      self._d_dot_left = 0.0
      self._d_dot_right = 0.0
      self._prev_d_left = d_left if left_line_visible else None
      self._prev_d_right = d_right if right_line_visible else None

    d_dot_left = self._d_dot_left
    d_dot_right = self._d_dot_right

    # Time-To-Cross (TTC) for painted lines
    ttc_left = max(0.0, d_left) / abs(d_dot_left) if d_dot_left < -MIN_TTC_CLOSING_SPEED_MPS else 99.0
    ttc_right = max(0.0, d_right) / abs(d_dot_right) if d_dot_right < -MIN_TTC_CLOSING_SPEED_MPS else 99.0

    # Curve Apex Allowance using geometric lane-line curvature (+road_curv = right curve, -road_curv = left curve)
    road_curv = self.road_curvature
    left_inside_curve = road_curv < -APEX_CUT_CURVATURE_THRESH
    right_inside_curve = road_curv > APEX_CUT_CURVATURE_THRESH
    d_thresh_left = max(-0.08 + offset_m, d_thresh - APEX_CUT_BUFFER_M) if left_inside_curve else d_thresh
    d_thresh_right = max(-0.08 + offset_m, d_thresh - APEX_CUT_BUFFER_M) if right_inside_curve else d_thresh
    ttc_prox_left = 0.0 if left_inside_curve else ttc_line_prox
    ttc_prox_right = 0.0 if right_inside_curve else ttc_line_prox
    left_apex_suppressed = (
      not torque_unit_nm and not left_blindspot and
      road_curv < -APEX_ACTIVE_STEER_CURV_THRESH and
      steering_torque > APEX_ACTIVE_STEER_CAN_TORQUE
    )
    right_apex_suppressed = (
      not torque_unit_nm and not right_blindspot and
      road_curv > APEX_ACTIVE_STEER_CURV_THRESH and
      steering_torque < -APEX_ACTIVE_STEER_CAN_TORQUE
    )
    if left_line_visible and right_line_visible:
      # Narrow-lane pinch guard: reject implausibly pinched lanes (< 2.45m) and avoid lane-center triggers
      lane_width = right_y - left_y
      half_clearance = 0.5 * (d_left + d_right)
      if lane_width < MIN_VALID_LANE_WIDTH_M:
        d_thresh_left = min(d_thresh_left, -0.08)
        d_thresh_right = min(d_thresh_right, -0.08)
        ttc_prox_left = 0.0
        ttc_prox_right = 0.0
      else:
        d_thresh_left = min(d_thresh_left, max(-0.06, half_clearance - PINCH_HALF_CLEARANCE_MARGIN_M))
        d_thresh_right = min(d_thresh_right, max(-0.06, half_clearance - PINCH_HALF_CLEARANCE_MARGIN_M))
        ttc_prox_left = min(ttc_prox_left, max(0.0, (half_clearance - PINCH_TTC_CLEARANCE_MARGIN_M) - d_thresh_left))
        ttc_prox_right = min(ttc_prox_right, max(0.0, (half_clearance - PINCH_TTC_CLEARANCE_MARGIN_M) - d_thresh_right))
    elif left_line_visible and right_edge_visible:
      # Single-line narrow-road pinch guard using right road edge when right painted line is absent
      half_clearance = 0.5 * (d_left + d_right_edge)
      d_thresh_left = min(d_thresh_left, max(-0.06, half_clearance - PINCH_HALF_CLEARANCE_MARGIN_M))
      ttc_prox_left = min(ttc_prox_left, max(0.0, (half_clearance - PINCH_TTC_CLEARANCE_MARGIN_M) - d_thresh_left))
    elif right_line_visible and left_edge_visible:
      # Single-line narrow-road pinch guard using left road edge when left painted line is absent
      half_clearance = 0.5 * (d_left_edge + d_right)
      d_thresh_right = min(d_thresh_right, max(-0.06, half_clearance - PINCH_HALF_CLEARANCE_MARGIN_M))
      ttc_prox_right = min(ttc_prox_right, max(0.0, (half_clearance - PINCH_TTC_CLEARANCE_MARGIN_M) - d_thresh_right))

    # Proximity-gated & debounced TTC / position triggers (with extra blind-spot approach margin on occupied sides)
    eff_ttc_prox_left = ttc_prox_left + (BSD_TTC_PROX_BONUS_M if left_blindspot else 0.0)
    eff_ttc_prox_right = ttc_prox_right + (BSD_TTC_PROX_BONUS_M if right_blindspot else 0.0)
    left_eligible = left_line_visible and left_trigger_quality and not steer_suppressed and not left_blinker_suppressed and not left_apex_suppressed
    right_eligible = right_line_visible and right_trigger_quality and not steer_suppressed and not right_blinker_suppressed and not right_apex_suppressed

    if left_eligible and d_left < (d_thresh_left + eff_ttc_prox_left) and ttc_left < ttc_thresh:
      self._ttc_left_timer += dt
    else:
      self._ttc_left_timer = 0.0

    if right_eligible and d_right < (d_thresh_right + eff_ttc_prox_right) and ttc_right < ttc_thresh:
      self._ttc_right_timer += dt
    else:
      self._ttc_right_timer = 0.0

    if left_eligible and d_left < d_thresh_left:
      if d_left < (d_thresh_left - POS_IMMEDIATE_CROSS_M) or left_blindspot:
        self._pos_left_timer = POS_CONFIRM_TIME_S
      else:
        self._pos_left_timer += dt
    else:
      self._pos_left_timer = 0.0

    if right_eligible and d_right < d_thresh_right:
      if d_right < (d_thresh_right - POS_IMMEDIATE_CROSS_M) or right_blindspot:
        self._pos_right_timer = POS_CONFIRM_TIME_S
      else:
        self._pos_right_timer += dt
    else:
      self._pos_right_timer = 0.0

    hands_off_rail = (not torque_unit_nm) and (self._opposing_torque_filt < 35.0)
    hyst_base = 0.04 if hands_off_rail else NUDGE_RELEASE_HYSTERESIS_M
    hyst_d_dot_limit = 0.06 if hands_off_rail else 0.03
    left_hyst = hyst_base if (self._nudge_side == "left" and d_dot_left < hyst_d_dot_limit) else 0.0
    right_hyst = hyst_base if (self._nudge_side == "right" and d_dot_right < hyst_d_dot_limit) else 0.0
    sustain_margin_left = min(0.055, eff_ttc_prox_left)
    sustain_margin_right = min(0.055, eff_ttc_prox_right)
    sustain_recede_cap = 0.05 if hands_off_rail else 0.015

    sustain_left_line = (
      (self._nudge_side == "left") and
      ((d_left < d_thresh_left + eff_ttc_prox_left and d_dot_left < -0.015) or
       (d_left < d_thresh_left + sustain_margin_left and d_dot_left < sustain_recede_cap))
    )
    sustain_right_line = (
      (self._nudge_side == "right") and
      ((d_right < d_thresh_right + eff_ttc_prox_right and d_dot_right < -0.015) or
       (d_right < d_thresh_right + sustain_margin_right and d_dot_right < sustain_recede_cap))
    )

    # 8. Candidate Trigger Detection (Left vs. Right painted lane lines before override cooldown gating)
    # Require the vehicle not to be already receding strongly back into the lane on initial entry.
    left_recede_cap = MAX_DEEP_ENTRY_RECEDE_SPEED_MPS if d_left < (d_thresh_left - POS_IMMEDIATE_CROSS_M) else MAX_ENTRY_RECEDE_SPEED_MPS
    right_recede_cap = MAX_DEEP_ENTRY_RECEDE_SPEED_MPS if d_right < (d_thresh_right - POS_IMMEDIATE_CROSS_M) else MAX_ENTRY_RECEDE_SPEED_MPS
    left_entry_allowed = (self._nudge_side == "left") or (d_dot_left < left_recede_cap)
    right_entry_allowed = (self._nudge_side == "right") or (d_dot_right < right_recede_cap)
    raw_trigger_left_line = (
      left_eligible and
      left_entry_allowed and
      ((self._nudge_side == "left" and d_left < (d_thresh_left + left_hyst)) or
       self._pos_left_timer >= POS_CONFIRM_TIME_S - 1e-6 or
       self._ttc_left_timer >= TTC_CONFIRM_TIME_S or
       sustain_left_line)
    )

    raw_trigger_right_line = (
      right_eligible and
      right_entry_allowed and
      ((self._nudge_side == "right" and d_right < (d_thresh_right + right_hyst)) or
       self._pos_right_timer >= POS_CONFIRM_TIME_S - 1e-6 or
       self._ttc_right_timer >= TTC_CONFIRM_TIME_S or
       sustain_right_line)
    )

    # 9. Directional Driver Override, Latched Cooldown & Hands-On Detection
    if self._override_cooldown_left > 0.0:
      holding_left = (abs(steering_torque) > 0.35) if torque_unit_nm else (steering_torque > OVERRIDE_HOLD_CAN_TORQUE)
      left_returned_safe = (not left_line_visible or d_left > d_thresh_left + 0.12)
      if holding_left:
        self._override_cooldown_left = max(self._override_cooldown_left - dt, 0.35)
      elif left_returned_safe:
        self._override_cooldown_left = 0.0
      else:
        self._override_cooldown_left = max(0.0, self._override_cooldown_left - dt)

    if self._override_cooldown_right > 0.0:
      holding_right = (abs(steering_torque) > 0.35) if torque_unit_nm else (steering_torque < -OVERRIDE_HOLD_CAN_TORQUE)
      right_returned_safe = (not right_line_visible or d_right > d_thresh_right + 0.12)
      if holding_right:
        self._override_cooldown_right = max(self._override_cooldown_right - dt, 0.35)
      elif right_returned_safe:
        self._override_cooldown_right = 0.0
      else:
        self._override_cooldown_right = max(0.0, self._override_cooldown_right - dt)

    self._recede_cooldown_left, self._recede_elapsed_left = _update_recede_cooldown(
      self._recede_cooldown_left, self._recede_elapsed_left, left_line_visible, d_left, d_thresh_left, d_dot_left, dt
    )
    self._recede_cooldown_right, self._recede_elapsed_right = _update_recede_cooldown(
      self._recede_cooldown_right, self._recede_elapsed_right, right_line_visible, d_right, d_thresh_right, d_dot_right, dt
    )

    if raw_trigger_left_line or self._nudge_side == "left" or self.desired_curvature > ACTIVE_CURVATURE_EPS:
      candidate_side = "left"
    elif raw_trigger_right_line or self._nudge_side == "right" or self.desired_curvature < -ACTIVE_CURVATURE_EPS:
      candidate_side = "right"
    else:
      candidate_side = None

    if candidate_side is None:
      self.assist_torque_baseline = 0.0
      if not self.active and self._override_cooldown_left <= 0.0 and self._override_cooldown_right <= 0.0:
        alpha_torque = float(dt / (IDLE_TORQUE_TAU_S + dt))
        self._idle_torque = (1.0 - alpha_torque) * self._idle_torque + alpha_torque * steering_torque
    elif self._prev_candidate_side is None and not self.active:
      if candidate_side == "left":
        self.assist_torque_baseline = float(np.clip(self._idle_torque, -MAX_CURVE_HOLD_BASE_TORQUE, 0.0))
      else:
        self.assist_torque_baseline = float(np.clip(self._idle_torque, 0.0, MAX_CURVE_HOLD_BASE_TORQUE))
    elif self._prev_candidate_side != candidate_side:
      self.assist_torque_baseline = 0.0
    self._prev_candidate_side = candidate_side

    assist_base = self.assist_torque_baseline
    bsd_active_side = (candidate_side == "left" and bool(left_blindspot)) or (candidate_side == "right" and bool(right_blindspot))
    self.bsd_escalation_active = bool(bsd_active_side)
    if candidate_side == "left" and not torque_unit_nm:
      raw_opposing = max(0.0, steering_torque - min(0.0, assist_base))
    elif candidate_side == "right" and not torque_unit_nm:
      raw_opposing = max(0.0, max(0.0, assist_base) - steering_torque)
    else:
      raw_opposing = 0.0
    if candidate_side is None:
      self._opposing_torque_filt = 0.0
    else:
      alpha_opp = float(dt / (LKA_OPPOSING_TORQUE_TAU_S + dt))
      self._opposing_torque_filt = (1.0 - alpha_opp) * self._opposing_torque_filt + alpha_opp * raw_opposing

    opposing_override_thresh = BSD_OVERRIDE_OPPOSING_CAN_TORQUE if bsd_active_side else OVERRIDE_OPPOSING_CAN_TORQUE
    post_arrest_release = False
    inward_pause = False
    if torque_unit_nm:
      self._override_confirm_timer = 0.0
      self._straighten_confirm_timer = 0.0
      self._inward_confirm_timer = 0.0
      driver_override = steering_pressed or abs(steering_torque) > OVERRIDE_TORQUE_THRESHOLD
    else:
      # Positive CAN steeringTorque = driver pushing LEFT; negative = driver pushing RIGHT.
      # Assisting / inward release compares against any curve-holding baseline latched before
      # departure so steady understeer torque into a turn doesn't block LKA, while straights
      # still yield at 55-65 CAN units and opposing pushes still override at 175 CAN units
      # (raised to 245 CAN when departing toward an occupied blind spot).
      if candidate_side == "left":
        torque_exceeded = steering_torque > opposing_override_thresh
      elif candidate_side == "right":
        torque_exceeded = steering_torque < -opposing_override_thresh
      else:
        torque_exceeded = steering_pressed or abs(steering_torque) > opposing_override_thresh

      self._override_confirm_timer = (self._override_confirm_timer + dt) if torque_exceeded else 0.0
      if candidate_side is not None:
        driver_override = self._override_confirm_timer >= OVERRIDE_CONFIRM_TIME_S
      else:
        driver_override = torque_exceeded

      # Inward recovery steering pauses assist with a brief anti-chatter cooldown so releasing resumes cleanly;
      # light opposing straightening pressure releases with brief cooldown once outward drift has been arrested.
      if not driver_override and candidate_side is not None:
        left_inward = (candidate_side == "left" and steering_torque < min(0.0, assist_base) - POST_ARREST_INWARD_CAN_TORQUE)
        right_inward = (candidate_side == "right" and steering_torque > max(0.0, assist_base) + POST_ARREST_INWARD_CAN_TORQUE)
        self._inward_confirm_timer = (self._inward_confirm_timer + dt) if (left_inward or right_inward) else 0.0
        inward_pause = self._inward_confirm_timer >= POST_ARREST_CONFIRM_TIME_S
        if not inward_pause and self.active:
          left_straighten = (
            self._episode_timer >= 0.15 and
            candidate_side == "left" and
            (d_dot_left >= 0.08 or (d_left >= d_thresh_left - 0.02 and d_dot_left >= -0.005)) and
            steering_torque > POST_ARREST_STRAIGHTEN_CAN_TORQUE
          )
          right_straighten = (
            self._episode_timer >= 0.15 and
            candidate_side == "right" and
            (d_dot_right >= 0.08 or (d_right >= d_thresh_right - 0.02 and d_dot_right >= -0.005)) and
            steering_torque < -POST_ARREST_STRAIGHTEN_CAN_TORQUE
          )
          self._straighten_confirm_timer = (self._straighten_confirm_timer + dt) if (left_straighten or right_straighten) else 0.0
          if self._straighten_confirm_timer >= POST_ARREST_CONFIRM_TIME_S:
            post_arrest_release = True
            self._straighten_confirm_timer = 0.0
        else:
          self._straighten_confirm_timer = 0.0
      else:
        self._inward_confirm_timer = 0.0
        self._straighten_confirm_timer = 0.0

    if driver_override:
      if candidate_side == "left":
        self._override_cooldown_left = OVERRIDE_COOLDOWN_S
      elif candidate_side == "right":
        self._override_cooldown_right = OVERRIDE_COOLDOWN_S
    elif post_arrest_release:
      if candidate_side == "left":
        self._override_cooldown_left = max(self._override_cooldown_left, POST_ARREST_COOLDOWN_S)
      elif candidate_side == "right":
        self._override_cooldown_right = max(self._override_cooldown_right, POST_ARREST_COOLDOWN_S)
    elif inward_pause:
      if candidate_side == "left":
        self._override_cooldown_left = max(self._override_cooldown_left, INWARD_PAUSE_COOLDOWN_S)
      elif candidate_side == "right":
        self._override_cooldown_right = max(self._override_cooldown_right, INWARD_PAUSE_COOLDOWN_S)

    # Confirm actual driver hands-on steering torque (distinct from passive wheel inertia while EPS moves,
    # and never satisfied merely by coasting back through lane center hands-off).
    if (driver_override and candidate_side is not None) or post_arrest_release:
      self._hands_on_confirm_timer = 0.0
      driver_hands_on = True
    else:
      if torque_unit_nm:
        hands_torque = steering_pressed or abs(steering_torque) > OVERRIDE_TORQUE_THRESHOLD
      elif not self.active:
        hands_torque = steering_pressed or abs(steering_torque) >= HANDS_ON_IDLE_CAN_TORQUE
      else:
        hands_torque = (
          (candidate_side == "left" and steering_torque <= -HANDS_ON_ASSISTING_CAN_TORQUE) or
          (candidate_side == "right" and steering_torque >= HANDS_ON_ASSISTING_CAN_TORQUE)
        )
      if hands_torque:
        self._hands_on_confirm_timer += dt
      else:
        self._hands_on_confirm_timer = 0.0
      driver_hands_on = self._hands_on_confirm_timer >= HANDS_ON_CONFIRM_TIME_S

    if driver_hands_on:
      self._clear_hands_off_tracking()

    trigger_left_line = raw_trigger_left_line and (self._override_cooldown_left <= 0.0) and (self._recede_cooldown_left <= 0.0)
    trigger_right_line = raw_trigger_right_line and (self._override_cooldown_right <= 0.0) and (self._recede_cooldown_right <= 0.0)

    # 10. Compute Drift-Stopping Boundary Guidance (3-zone torque-adaptive & asymmetrically damped rail)
    target_curvature = 0.0
    is_left_nudge = False
    is_right_nudge = False
    self.active_d_err = 0.0
    v2_eff = max(v_ego * v_ego, 25.0)

    if bsd_active_side:
      kp_lat, kd_out, accel_cap, curv_cap = BSD_KP_LAT, BSD_KD_LAT, BSD_MAX_LAT_ACCEL, BSD_MAX_DELTA_CURV
    elif torque_unit_nm:
      kp_lat, kd_out, accel_cap, curv_cap = LKA_KP_LAT_ZONES[1], LKA_KD_OUT_ZONES[1], LKA_MAX_INWARD_ACCEL_MPS2, LKA_MAX_DELTA_CURV_ZONES[1]
    else:
      zone_bps = (LKA_TORQUE_ZONE_HANDS_OFF, LKA_TORQUE_ZONE_RESTING, LKA_TORQUE_ZONE_PUSH)
      kp_lat = float(np.interp(self._opposing_torque_filt, zone_bps, LKA_KP_LAT_ZONES))
      kd_out = float(np.interp(self._opposing_torque_filt, zone_bps, LKA_KD_OUT_ZONES))
      accel_cap = float(np.interp(self._opposing_torque_filt, zone_bps,
                                  (LKA_HANDS_OFF_MAX_LAT_ACCEL, LKA_MAX_INWARD_ACCEL_MPS2, LKA_PUSH_MAX_LAT_ACCEL)))
      curv_cap = float(np.interp(self._opposing_torque_filt, zone_bps, LKA_MAX_DELTA_CURV_ZONES))
    eff_accel_cap = min(accel_cap, curv_cap * v2_eff)
    self.inward_accel_cap = eff_accel_cap

    recede_release = False
    active_nudge_side = None
    if not driver_override and not post_arrest_release and not inward_pause and not self._lockout:
      if trigger_left_line:
        active_nudge_side = "left"
      elif trigger_right_line:
        active_nudge_side = "right"

    is_hands_off = (not torque_unit_nm) and (not bsd_active_side) and (self._opposing_torque_filt < 35.0)
    recede_speed = LKA_HANDS_OFF_RECEDE_RELEASE_SPEED_MPS if is_hands_off else LKA_RECEDE_RELEASE_SPEED_MPS
    recede_confirm = LKA_HANDS_OFF_RECEDE_RELEASE_CONFIRM_S if is_hands_off else LKA_RECEDE_RELEASE_CONFIRM_S
    recede_progress = LKA_HANDS_OFF_RECEDE_RELEASE_PROGRESS_M if is_hands_off else LKA_RECEDE_RELEASE_PROGRESS_M
    near_thresh_recede_speed = 0.10 if is_hands_off else 0.05

    if active_nudge_side is not None and self._nudge_side == active_nudge_side:
      cur_d = d_left if active_nudge_side == "left" else d_right
      cur_d_dot = d_dot_left if active_nudge_side == "left" else d_dot_right
      cur_d_thresh = d_thresh_left if active_nudge_side == "left" else d_thresh_right
      self._episode_min_d = cur_d if self._episode_min_d is None else min(self._episode_min_d, cur_d)
      if cur_d_dot >= recede_speed:
        self._recede_confirm_timer += dt
      elif cur_d_dot < 0.0:
        self._recede_confirm_timer = 0.0
      else:
        self._recede_confirm_timer = max(0.0, self._recede_confirm_timer - dt)

      if (
        self._recede_confirm_timer >= recede_confirm - 1e-6 and
        (cur_d - self._episode_min_d) >= recede_progress and
        cur_d >= cur_d_thresh - LKA_RECEDE_RELEASE_MAX_OUTSIDE_M
      ) or (
        self._episode_timer >= 0.15 and
        cur_d_dot >= near_thresh_recede_speed and
        cur_d >= cur_d_thresh - 0.03 and
        abs(self._prev_curvature) <= ACTIVE_CURVATURE_EPS
      ):
        recede_release = True
        if active_nudge_side == "left":
          self._recede_cooldown_left = LKA_RECEDE_RELEASE_COOLDOWN_S
          self._recede_elapsed_left = 0.0
        else:
          self._recede_cooldown_right = LKA_RECEDE_RELEASE_COOLDOWN_S
          self._recede_elapsed_right = 0.0
        self._recede_confirm_timer = 0.0
        self._episode_min_d = None
    elif active_nudge_side is not None:
      self._episode_min_d = d_left if active_nudge_side == "left" else d_right
      self._recede_confirm_timer = 0.0
    else:
      self._episode_min_d = None
      self._recede_confirm_timer = 0.0

    active_d_dot = 0.0
    if not driver_override and not post_arrest_release and not inward_pause and not recede_release:
      if trigger_left_line:
        is_left_nudge = True
        active_d_dot = d_dot_left
        if not self._lockout:
          d_lim = d_thresh_left + left_hyst
          sustain_err = min(0.02, (d_thresh_left + sustain_margin_left) - d_left) if sustain_left_line else 0.0
          d_err = max(0.0, d_lim - d_left, sustain_err)
          self.active_d_err = max(0.0, d_thresh_left - d_left)
          if not bsd_active_side and self.active_d_err > LKA_DEEP_CROSS_START_M and active_d_dot < -0.05:
            deep_frac = float(np.clip((self.active_d_err - LKA_DEEP_CROSS_START_M) / LKA_DEEP_CROSS_SPAN_M, 0.0, 1.0))
            boosted_accel = min(LKA_PUSH_MAX_LAT_ACCEL, accel_cap + deep_frac * LKA_DEEP_CROSS_ACCEL_BONUS)
            boosted_curv = curv_cap + deep_frac * LKA_DEEP_CROSS_CURV_BONUS
            eff_accel_cap = min(boosted_accel, boosted_curv * v2_eff)
            self.inward_accel_cap = eff_accel_cap
          kd = kd_out if d_dot_left < 0.0 else LKA_KD_IN_LAT
          raw_lat = kp_lat * d_err - kd * d_dot_left
          rail_hold_lat = min(LKA_RAIL_HOLD_MIN_LAT_ACCEL, max(0.0, (d_lim - d_left) / 0.10) * LKA_RAIL_HOLD_MIN_LAT_ACCEL)
          cmd_lat = min(eff_accel_cap, max(rail_hold_lat, raw_lat))
          # Positive curvature turns RIGHT away from left lane line
          target_curvature = float(cmd_lat / v2_eff)
      elif trigger_right_line:
        is_right_nudge = True
        active_d_dot = d_dot_right
        if not self._lockout:
          d_lim = d_thresh_right + right_hyst
          sustain_err = min(0.02, (d_thresh_right + sustain_margin_right) - d_right) if sustain_right_line else 0.0
          d_err = max(0.0, d_lim - d_right, sustain_err)
          self.active_d_err = max(0.0, d_thresh_right - d_right)
          if not bsd_active_side and self.active_d_err > LKA_DEEP_CROSS_START_M and active_d_dot < -0.05:
            deep_frac = float(np.clip((self.active_d_err - LKA_DEEP_CROSS_START_M) / LKA_DEEP_CROSS_SPAN_M, 0.0, 1.0))
            boosted_accel = min(LKA_PUSH_MAX_LAT_ACCEL, accel_cap + deep_frac * LKA_DEEP_CROSS_ACCEL_BONUS)
            boosted_curv = curv_cap + deep_frac * LKA_DEEP_CROSS_CURV_BONUS
            eff_accel_cap = min(boosted_accel, boosted_curv * v2_eff)
            self.inward_accel_cap = eff_accel_cap
          kd = kd_out if d_dot_right < 0.0 else LKA_KD_IN_LAT
          raw_lat = kp_lat * d_err - kd * d_dot_right
          rail_hold_lat = min(LKA_RAIL_HOLD_MIN_LAT_ACCEL, max(0.0, (d_lim - d_right) / 0.10) * LKA_RAIL_HOLD_MIN_LAT_ACCEL)
          cmd_lat = min(eff_accel_cap, max(rail_hold_lat, raw_lat))
          # Negative curvature turns LEFT away from right lane line
          target_curvature = -float(cmd_lat / v2_eff)

    actively_nudging = (is_left_nudge or is_right_nudge) and abs(target_curvature) > 0.0
    if is_left_nudge and abs(target_curvature) > 0.0:
      self._nudge_side = "left"
    elif is_right_nudge and abs(target_curvature) > 0.0:
      self._nudge_side = "right"
    else:
      self._nudge_side = None

    # Clamp lateral acceleration to the active torque-zone / BSD ceiling
    max_curvature = eff_accel_cap / v2_eff
    target_curvature = float(np.clip(target_curvature, -max_curvature, max_curvature))

    # 11. Rolling 30-Second Anti-Lazy Hands-Off Timeout (5s Warning / 15s Cutoff)
    nudge_triggered = is_left_nudge or is_right_nudge
    override_active = driver_override or post_arrest_release or inward_pause or (self._override_cooldown_left > 0.0) or (self._override_cooldown_right > 0.0)
    active_push_step = actively_nudging and not override_active and not self._lockout

    if active_push_step or self.active:
      self._episode_timer += dt
    else:
      self._episode_timer = 0.0

    self._record_window_sample(dt, dt if active_push_step else 0.0)

    if not self._lockout:
      if not self._hands_off_warned:
        if self._window_active_dt >= HANDS_OFF_WARN_S - 1e-6:
          self._hands_off_warned = True
          # Include any overshoot past HANDS_OFF_WARN_S in the grace timer so large-dt steps hit 15.0s exact
          self._hands_off_grace_timer = max(0.0, self._window_active_dt - HANDS_OFF_WARN_S)
      else:
        if self._window_active_dt <= 0.0 and not nudge_triggered:
          self._hands_off_warned = False
          self._hands_off_grace_timer = 0.0
        else:
          self._hands_off_grace_timer += dt

      if self._hands_off_warned and (
        self._window_active_dt >= HANDS_OFF_LOCKOUT_S - 1e-6 or
        (self._hands_off_grace_timer >= HANDS_OFF_GRACE_S - 1e-6 and nudge_triggered)
      ):
        self._lockout = True

    if self._lockout:
      target_curvature = 0.0
      self._nudge_side = None
      actively_nudging = False
      self.alert = LaneKeepAlert.EMERGENCY_DEPARTURE
    elif self._hands_off_warned and (
      self._window_active_dt >= HANDS_OFF_CHIME_S - 1e-6 or
      self._hands_off_grace_timer >= HANDS_OFF_CHIME_GRACE_S - 1e-6
    ):
      self.alert = LaneKeepAlert.KEEP_HANDS_ON_WHEEL_CHIME
    elif self._hands_off_warned:
      self.alert = LaneKeepAlert.KEEP_HANDS_ON_WHEEL
    else:
      self.alert = LaneKeepAlert.NONE

    if all_blinkers_suppressed:
      self.nudge_active = False
      self.active = False
      self.desired_curvature = 0.0
      self._prev_curvature = 0.0
      self.desired_lat_accel = 0.0
      self._nudge_side = None
      self._episode_timer = 0.0
      self._recede_confirm_timer = 0.0
      self._pos_left_timer = 0.0
      self._pos_right_timer = 0.0
      self.road_curvature = 0.0
      self._episode_min_d = None
      self._left_yellow_hold = 0.0
      self._right_yellow_hold = 0.0
      self.left_line_state = 0
      self.right_line_state = 0
      self.gradient_opacity = 0.0
      self.active_d_err = 0.0
      return

    self.nudge_active = bool(actively_nudging and not override_active and not self._lockout)

    # 12. Asymmetric S-Curve Envelope Smoothing Filter (closing-speed adaptive onset, crisp release)
    if override_active or recede_release:
      self.desired_curvature = 0.0
    else:
      if abs(target_curvature) > abs(self._prev_curvature) and (target_curvature * self._prev_curvature >= 0.0):
        if bsd_active_side:
          tau = BSD_TAU_SMOOTH
        else:
          closing_speed = max(0.0, -active_d_dot) if actively_nudging else 0.0
          tau = float(np.interp(closing_speed, (CLOSING_SPEED_SLOW_MPS, CLOSING_SPEED_FAST_MPS),
                                (TAU_SMOOTH_SLOW, TAU_SMOOTH_FAST)))
      else:
        tau = TAU_RELEASE
      alpha = float(dt / (tau + dt))
      self.desired_curvature = (1.0 - alpha) * self._prev_curvature + alpha * target_curvature
      if abs(target_curvature) == 0.0 and abs(self.desired_curvature) <= ACTIVE_CURVATURE_EPS:
        self.desired_curvature = 0.0
    self._prev_curvature = self.desired_curvature
    self.desired_lat_accel = float(self.desired_curvature * (v_ego * v_ego))

    # 13. Active Actuation & Solid Cluster Line Visibility States (>= 1.0s minimum yellow hold)
    self.active = bool(self.nudge_active or abs(self.desired_curvature) > ACTIVE_CURVATURE_EPS)

    if (is_left_nudge and self.nudge_active) or (self.active and self.desired_curvature > ACTIVE_CURVATURE_EPS):
      active_side = "left"
    elif (is_right_nudge and self.nudge_active) or (self.active and self.desired_curvature < -ACTIVE_CURVATURE_EPS):
      active_side = "right"
    else:
      active_side = None

    if not steer_suppressed and active_side == "left":
      self._left_yellow_hold = YELLOW_LINE_HOLD_S
      self._right_yellow_hold = 0.0
    else:
      self._left_yellow_hold = max(0.0, self._left_yellow_hold - dt)

    if not steer_suppressed and active_side == "right":
      self._right_yellow_hold = YELLOW_LINE_HOLD_S
      self._left_yellow_hold = 0.0
    else:
      self._right_yellow_hold = max(0.0, self._right_yellow_hold - dt)

    left_yellow = (not steer_suppressed and active_side == "left") or (self._left_yellow_hold > 0.0)
    right_yellow = (not steer_suppressed and active_side == "right") or (self._right_yellow_hold > 0.0)

    # Suppressed during sharp cornering (>= 20 deg + 1.5s unwind cooldown) for white lines and new triggers,
    # while allowing an already-latched >= 1.0s amber hold to finish cleanly without truncation.
    if left_yellow:
      self.left_line_state = 3  # Amber / Yellow
    elif not steer_suppressed and left_line_visible:
      self.left_line_state = 1  # Solid White
    else:
      self.left_line_state = 0

    if right_yellow:
      self.right_line_state = 3  # Amber / Yellow
    elif not steer_suppressed and right_line_visible:
      self.right_line_state = 1  # Solid White
    else:
      self.right_line_state = 0

    # 14. UI Gradient State
    if self.active or left_yellow or right_yellow:
      proximity = max(0.0, min(1.0, abs(self.desired_lat_accel) / max(self.inward_accel_cap, 1e-3)))
      self.gradient_opacity = float(0.35 + 0.65 * proximity)
    else:
      self.gradient_opacity = 0.0


def extract_lane_keep_visual_state(lateral_state) -> tuple[bool, bool, float, float]:
  """
  Single-source UI helper reading 100 Hz LKA visual state published by controlsd
  on StarPilotLateralState.
  Returns (is_left_nudge, is_right_nudge, opacity, ribbon_width).
  """
  if lateral_state is None or not bool(getattr(lateral_state, "lkaArmed", False)):
    return False, False, 0.0, DEFAULT_GRADIENT_WIDTH

  is_left = int(getattr(lateral_state, "lkaLeftLineState", 0)) == 3
  is_right = int(getattr(lateral_state, "lkaRightLineState", 0)) == 3
  width = float(getattr(lateral_state, "lkaGradientWidth", DEFAULT_GRADIENT_WIDTH) or DEFAULT_GRADIENT_WIDTH)
  if not (is_left or is_right):
    return False, False, 0.0, width

  opacity = float(getattr(lateral_state, "lkaGradientOpacity", 0.0))
  return is_left, is_right, opacity, width
