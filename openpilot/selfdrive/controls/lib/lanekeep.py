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

# Painted-Line Trigger Thresholds (EyeSight-aligned onset with zero-lag TTC lookahead)
STANDARD_LINE_MARGIN_M = 0.035
STANDARD_TTC_PROX_M = 0.28
STANDARD_TTC_THRESH_S = 0.72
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

# Layer 1: Overdamped Parallel-Line Boundary Controller (no opposing-torque push-up)
LKA_KP_LAT = 0.36                          # s^-2 gentle position gain
LKA_KD_OUT_LAT = 1.15                      # s^-1 strong outward closing-speed damping (d_dot < 0)
LKA_KD_IN_LAT = 2.00                       # s^-1 overdamped inward receding damping (d_dot >= 0)
LKA_MAX_LAT_ACCEL = 0.22                   # m/s^2 soft parallel-to-line arrest ceiling
LKA_MAX_DELTA_CURV = 0.0018                # 1/m low-speed cap preventing 1/v^2 wheel yank
LKA_RAIL_HOLD_MIN_LAT_ACCEL = 0.025        # m/s^2 feather-light hold for steady line-riding
LKA_DEEP_CROSS_START_M = 0.12              # meters over boundary before deep-departure headroom ramps
LKA_DEEP_CROSS_SPAN_M = 0.18               # depth span over which deep-departure headroom finishes ramping
LKA_DEEP_CROSS_ACCEL_BONUS = 0.10          # m/s^2 extra headroom up to 0.32 m/s^2 while still drifting out
LKA_DEEP_CROSS_CURV_BONUS = 0.0010         # 1/m extra curvature cap headroom up to 0.0028 1/m
LKA_FAST_CLOSE_START_MPS = 0.25            # closing speed above which steep-approach ceiling ramps up
LKA_FAST_CLOSE_SPAN_MPS = 0.35             # reaches full steep-approach headroom by 0.60 m/s closing
LKA_FAST_CLOSE_ACCEL_BONUS = 0.28          # m/s^2 extra headroom up to 0.50 m/s^2 on steep approaches
LKA_FAST_CLOSE_CURV_BONUS = 0.0020         # 1/m extra low-speed curvature headroom up to 0.0038 1/m
LKA_STEEP_MAX_LAT_ACCEL = 0.50             # m/s^2 combined non-BSD ceiling (< BSD_MAX_LAT_ACCEL = 0.55)
LKA_STEEP_MAX_DELTA_CURV = 0.0038          # 1/m combined non-BSD low-speed curvature ceiling
LKA_OVER_LINE_KP_LAT = 0.68                # s^-2 gentle return pull while tire is still over the line (d < 0)
LKA_OVER_LINE_KD_IN_LAT = 1.25             # s^-1 return damping while still over the line (~0.18 m/s climb back in)
LKA_OVER_LINE_CAP_START_M = 0.08           # meters past line before steady over-line return headroom ramps
LKA_OVER_LINE_CAP_SPAN_M = 0.22            # reaches full steady over-line headroom by -0.30 m
LKA_OVER_LINE_ACCEL_BONUS = 0.14           # m/s^2 steady over-line headroom up to 0.36 m/s^2
LKA_OVER_LINE_CURV_BONUS = 0.0012          # 1/m steady over-line curvature headroom up to 0.0030 1/m
LKA_HANDS_OFF_ANCHOR_ZERO_TAU_S = 0.50     # s: relax outward-angled hands-off entry anchor smoothly to straight (0)
LKA_OUTSIDE_CURVE_MAX_LAT_ACCEL = 0.75     # m/s^2 one-way curve rail ceiling when bending away from line
OUTSIDE_CURVE_RAIL_MIN_CURV = 0.0004       # 1/m minimum geometric bend before curve rail engages

# Phase 2: Gentle Heading-Straightening (hands-off only, prevents cross-lane ping-pong)
LKA_STRAIGHTEN_KD = 0.85                   # (m/s^2) / (m/s) damping pulling inward speed back toward parallel
LKA_STRAIGHTEN_D_DOT_START = 0.04          # m/s parallel deadband once back inside the line
LKA_STRAIGHTEN_ENTRY_D_DOT = 0.06          # m/s minimum inward speed to enter Phase 2
LKA_STRAIGHTEN_ENTRY_CONFIRM_S = 0.08      # seconds debounce ignoring single-frame vision jitter
LKA_STRAIGHTEN_MIN_D_M = -0.02             # meters: tire must return near/inside paint before leveling out
LKA_STRAIGHTEN_MAX_LAT_ACCEL = 0.16        # m/s^2 capped counter-steer authority (~0.6-0.9 deg at highway speed)
LKA_STRAIGHTEN_MAX_DELTA_CURV = 0.0012     # 1/m low-speed counter-steer curvature cap
LKA_STRAIGHTEN_MAX_TIME_S = 2.00           # seconds maximum duration before clean release
LKA_STRAIGHTEN_MAX_INSIDE_M = 0.50         # meters inside d_thresh maximum before releasing
LKA_STRAIGHTEN_TAU = 0.08                  # seconds smoothing tau for Phase-2 counter-steer curvature

# Blind-Spot Departure Escalation (BSD_RCTA)
BSD_KP_LAT = 1.20
BSD_KD_OUT_LAT = 1.60
BSD_KD_IN_LAT = 1.80
BSD_MAX_LAT_ACCEL = 0.55
BSD_MAX_DELTA_CURV = 0.0045
BSD_TAU_SMOOTH = 0.08
BSD_TTC_PROX_BONUS_M = 0.05

# Driver Override, Sustained Pillow-Yield Exit & Inward Release
OVERRIDE_TORQUE_THRESHOLD = 0.5            # Nm (used only when torque_unit_nm=True)
OVERRIDE_OPPOSING_CAN_TORQUE = 230.0       # hard breakaway ceiling coordinated with Layer 2 elastic yield
BSD_OVERRIDE_OPPOSING_CAN_TORQUE = 275.0   # raised breakaway ceiling on occupied blind-spot side
OVERRIDE_HOLD_CAN_TORQUE = 120.0           # hysteresis torque keeping override cooldown latched
OVERRIDE_CONFIRM_TIME_S = 0.05
OVERRIDE_COOLDOWN_S = 1.20
YIELD_EXIT_CAN_TORQUE = 165.0              # sustained outward push completing elastic yield cleanly
BSD_YIELD_EXIT_CAN_TORQUE = 220.0
YIELD_EXIT_TIME_S = 0.55
BSD_YIELD_EXIT_TIME_S = 0.70
FAR_CROSS_EXIT_M = -0.55                   # release cleanly once clearly across into adjacent lane
MAX_CURVE_HOLD_BASE_TORQUE = 190.0
IDLE_TORQUE_TAU_S = 0.12
LKA_OPPOSING_TORQUE_TAU_S = 0.12
POST_ARREST_STRAIGHTEN_CAN_TORQUE = 95.0
POST_ARREST_INWARD_CAN_TORQUE = 55.0
POST_ARREST_CONFIRM_TIME_S = 0.04
POST_ARREST_COOLDOWN_S = 0.50
INWARD_PAUSE_COOLDOWN_S = 0.35

# Cornering, Curve-Apex & Entry Receding Gates
CORNERING_GATE_ANGLE_DEG = 30.0
POST_CORNERING_COOLDOWN_S = 1.5
MAX_ENTRY_RECEDE_SPEED_MPS = 0.01
MAX_DEEP_ENTRY_RECEDE_SPEED_MPS = 0.04
APEX_CUT_CURVATURE_THRESH = 0.0015
APEX_CUT_BUFFER_M = 0.08
APEX_ACTIVE_STEER_CURV_THRESH = 0.0025
APEX_ACTIVE_STEER_CAN_TORQUE = 75.0
POST_BLINKER_COOLDOWN_S = 2.0

# Confirmed Inward Recovery Release
LKA_RECEDE_RELEASE_SPEED_MPS = 0.08
LKA_RECEDE_RELEASE_CONFIRM_S = 0.15
LKA_RECEDE_RELEASE_PROGRESS_M = 0.03
LKA_RECEDE_RELEASE_MAX_OUTSIDE_M = 0.10
LKA_HANDS_OFF_RECEDE_RELEASE_SPEED_MPS = 0.15
LKA_HANDS_OFF_RECEDE_RELEASE_CONFIRM_S = 0.20
LKA_HANDS_OFF_RECEDE_RELEASE_PROGRESS_M = 0.06
LKA_HANDS_OFF_RECEDE_RELEASE_MAX_OUTSIDE_M = 0.08
LKA_RECEDE_RELEASE_COOLDOWN_S = 1.0
LKA_RECEDE_RELEASE_MIN_COOLDOWN_S = 0.25
LKA_RECEDE_REDRIFT_SPEED_MPS = -0.08
NUDGE_RELEASE_HYSTERESIS_M = 0.02

# Rolling 30-Second Anti-Lazy Hands-Off Timeout (5s visual / 10s chime / 15s lockout)
HANDS_OFF_WINDOW_S = 30.0
HANDS_OFF_WARN_S = 5.0
HANDS_OFF_CHIME_S = 10.0
HANDS_OFF_CHIME_GRACE_S = HANDS_OFF_CHIME_S - HANDS_OFF_WARN_S
HANDS_OFF_LOCKOUT_S = 15.0
HANDS_OFF_GRACE_S = HANDS_OFF_LOCKOUT_S - HANDS_OFF_WARN_S
HANDS_ON_IDLE_CAN_TORQUE = 85.0
HANDS_ON_ASSISTING_CAN_TORQUE = 115.0
HANDS_ON_CONFIRM_TIME_S = 0.12

# Smoothing & Complementary Velocity Estimation
TAU_SMOOTH_SLOW = 0.28
TAU_SMOOTH_FAST = 0.07
CLOSING_SPEED_SLOW_MPS = 0.12
CLOSING_SPEED_FAST_MPS = 0.45
TAU_RELEASE = 0.06
TAU_OVER_LINE_UNWIND = 0.28
TAU_VEL = 0.16               # fallback position-derivative tau when geometry is unavailable
TAU_VEL_COMP = 1.00          # matched complementary crossover tau when lane-line slope is valid
TAU_GEOM_FAST = 0.04
TAU_GEOM_SLOW = 1.00
MAX_GEOM_HIGHPASS_MPS = 0.90
MIN_GEOM_SPAN_M = 8.0
MAX_D_DOT_MPS = 1.5
MIN_TTC_CLOSING_SPEED_MPS = 0.14
TTC_CONFIRM_TIME_S = 0.08
ACTIVE_CURVATURE_EPS = 1.0e-5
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


def _fit_lane_line_geometry(
  model_v2, left_line_visible: bool, right_line_visible: bool
) -> tuple[float | None, float | None, float]:
  """Fit y(x) = c0 + c1*x + c2*x^2 to visible lane lines.

  Returns (slope_left, slope_right, road_curvature). Slopes are only returned when
  the fitted points span >= MIN_GEOM_SPAN_M so short/synthetic lines fall back cleanly.
  """
  lane_lines = getattr(model_v2, "laneLines", ())
  slopes: dict[int, float | None] = {1: None, 2: None}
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
      _, c1, c2 = np.linalg.solve(a_mat, b_vec)
      curv = float(2.0 * c2)
      if math.isfinite(curv):
        curvatures.append(float(np.clip(curv, -0.02, 0.02)))
      span_x = max(x for x, _ in pts) - min(x for x, _ in pts)
      if span_x >= MIN_GEOM_SPAN_M and math.isfinite(float(c1)):
        slopes[idx] = float(np.clip(float(c1), -0.25, 0.25))
    except (ValueError, TypeError, np.linalg.LinAlgError):
      continue
  road_curv = float(sum(curvatures) / len(curvatures)) if curvatures else 0.0
  return slopes[1], slopes[2], road_curv


def compute_lka_guided_curvature(
  current_curvature: float,
  anchor_curvature: float,
  lka_desired_curvature: float,
  d_dot: float,
  v_ego: float,
  nudge_right: bool,
  *,
  max_inward_accel: float = LKA_MAX_LAT_ACCEL,
  lka_peak_curvature: float | None = None,
  road_curvature: float = 0.0,
  d_err: float = 0.0,
  straighten_curvature: float = 0.0,
  max_straighten_accel: float = LKA_STRAIGHTEN_MAX_LAT_ACCEL,
  allow_outward_anchor_track: bool = True,
) -> tuple[float, float]:
  """Compute entry-anchored inward LKA curvature with optional capped Phase-2 heading straightening.

  - anchor tracks outward steering downward (min in inward coords) during Phase 1 so push stays
    bounded, freezes during Phase-2 counter-steer so straightening never ratchets anchor outward,
    and never climbs inward as LKA steers (preventing cross-lane ratcheting).
  - outside-curve rail blends smoothly from anchor_in up to LKA_OUTSIDE_CURVE_MAX_LAT_ACCEL
    strictly in the inward direction when geometric road_curvature curves away from the line.
  - NO d_err > 0.02 ratchet: once lka_desired_curvature drops toward 0 (car parallel to line),
    LKA unwinds smoothly back to rail_base_in. Only if the driver actively steers further inward
    than lka_peak_curvature does 0% outward pull apply.
  """
  del d_dot  # Parallel-line damping is handled cleanly inside LaneKeepController.
  sign = 1.0 if nudge_right else -1.0
  v2_eff = max(float(v_ego) * float(v_ego), 25.0)
  max_inward_push = max(0.0, float(max_inward_accel)) / v2_eff
  max_straighten_curv = min(max(0.0, float(max_straighten_accel)) / v2_eff, LKA_STRAIGHTEN_MAX_DELTA_CURV)
  str_out = min(max_straighten_curv, max(0.0, float(straighten_curvature)))

  cur_in = sign * float(current_curvature)
  freeze_anchor = (str_out > 0.0) or (not allow_outward_anchor_track)
  anchor_in = sign * float(anchor_curvature) if freeze_anchor else min(sign * float(anchor_curvature), cur_in)

  road_in = max(0.0, sign * float(road_curvature))
  max_curve_rail = LKA_OUTSIDE_CURVE_MAX_LAT_ACCEL / v2_eff
  curve_blend = float(np.clip(float(d_err) / 0.06, 0.0, 1.0)) if d_err > 0.0 else 0.0
  if abs(float(road_curvature)) >= OUTSIDE_CURVE_RAIL_MIN_CURV and road_in > anchor_in and curve_blend > 0.0:
    curve_target_in = min(road_in, max_curve_rail)
    rail_base_in = anchor_in + curve_blend * min(curve_target_in - anchor_in, max_curve_rail)
  else:
    rail_base_in = anchor_in

  lka_inward = max(0.0, sign * float(lka_desired_curvature))
  desired_in = rail_base_in + min(max_inward_push, lka_inward) - str_out

  peak_in = anchor_in if lka_peak_curvature is None else max(anchor_in, sign * float(lka_peak_curvature))
  if cur_in > peak_in + 1e-4:
    cmd_in = max(cur_in, desired_in)
  else:
    cmd_in = desired_in
  return float(sign * cmd_in), float(sign * anchor_in)


class LaneKeepController:
  def __init__(self, half_width: float = DEFAULT_VEHICLE_HALF_WIDTH, camera_offset: float = DEFAULT_CAMERA_OFFSET):
    self.w_half = half_width
    self.camera_offset = camera_offset

    # Public outputs
    self.active = False
    self.nudge_active = False
    self.straightening = False
    self.desired_curvature = 0.0
    self.straighten_curvature = 0.0
    self.guided_curvature = 0.0
    self.desired_lat_accel = 0.0
    self.left_line_state = 0   # 0: Off, 1: White, 3: Amber
    self.right_line_state = 0  # 0: Off, 1: White, 3: Amber
    self.alert = LaneKeepAlert.NONE
    self.road_curvature = 0.0
    self.assist_torque_baseline = 0.0
    self.inward_accel_cap = LKA_MAX_LAT_ACCEL
    self.active_d_err = 0.0
    self.bsd_escalation_active = False

    # Internal tracking
    self._prev_curvature = 0.0
    self._prev_straighten_curvature = 0.0
    self._prev_d_left: float | None = None
    self._prev_d_right: float | None = None
    self._d_dot_pos_left = 0.0
    self._d_dot_pos_right = 0.0
    self._d_dot_pos_lp_left = 0.0
    self._d_dot_pos_lp_right = 0.0
    self._vel_samples_left = 0
    self._vel_samples_right = 0
    self._geom_fast_left = 0.0
    self._geom_slow_left = 0.0
    self._geom_fast_right = 0.0
    self._geom_slow_right = 0.0
    self._geom_valid_left = False
    self._geom_valid_right = False
    self._d_dot_left = 0.0
    self._d_dot_right = 0.0
    self._dt_since_model = 0.0
    self._ttc_left_timer = 0.0
    self._ttc_right_timer = 0.0
    self._pos_left_timer = 0.0
    self._pos_right_timer = 0.0
    self._override_confirm_timer = 0.0
    self._yield_exit_timer = 0.0
    self._straighten_confirm_timer = 0.0
    self._inward_confirm_timer = 0.0
    self._override_cooldown_left = 0.0
    self._override_cooldown_right = 0.0
    self._left_yellow_hold = 0.0
    self._right_yellow_hold = 0.0
    self._nudge_side: str | None = None
    self._straighten_side: str | None = None
    self._straighten_entry_timer = 0.0
    self._straighten_timer = 0.0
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
    self._opposing_torque_filt = 0.0
    self._entry_curvature = 0.0
    self._peak_curvature = 0.0
    self._entry_side: str | None = None
    self._was_active = False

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

  def _update_side_velocity(
    self,
    *,
    visible: bool,
    d: float,
    geom_vel: float | None,
    dt_m: float,
    side: str,
  ) -> None:
    alpha_pos = float(dt_m / (TAU_VEL + dt_m))
    alpha_gf = float(dt_m / (TAU_GEOM_FAST + dt_m))
    alpha_gs = float(dt_m / (TAU_GEOM_SLOW + dt_m))
    prev_d = self._prev_d_left if side == "left" else self._prev_d_right
    d_dot_pos = self._d_dot_pos_left if side == "left" else self._d_dot_pos_right
    d_dot_pos_lp = self._d_dot_pos_lp_left if side == "left" else self._d_dot_pos_lp_right
    vel_samples = self._vel_samples_left if side == "left" else self._vel_samples_right
    gf = self._geom_fast_left if side == "left" else self._geom_fast_right
    gs = self._geom_slow_left if side == "left" else self._geom_slow_right
    g_valid = self._geom_valid_left if side == "left" else self._geom_valid_right

    if not visible:
      prev_d = None
      d_dot_pos = 0.0
      d_dot_pos_lp = 0.0
      vel_samples = 0
      gf = 0.0
      gs = 0.0
      g_valid = False
      d_dot_eff = 0.0
    else:
      if prev_d is not None:
        raw_d = float(np.clip((d - prev_d) / dt_m, -MAX_D_DOT_MPS, MAX_D_DOT_MPS))
        d_dot_pos = (1.0 - alpha_pos) * d_dot_pos + alpha_pos * raw_d
        vel_samples += 1
        alpha_comp = max(float(dt_m / (TAU_VEL_COMP + dt_m)), 1.0 / (vel_samples + 2))
        d_dot_pos_lp = (1.0 - alpha_comp) * d_dot_pos_lp + alpha_comp * raw_d
      prev_d = d
      if geom_vel is not None:
        gv = float(np.clip(geom_vel, -MAX_D_DOT_MPS, MAX_D_DOT_MPS))
        if not g_valid:
          gf = gv
          gs = gv
          g_valid = True
        else:
          gf = (1.0 - alpha_gf) * gf + alpha_gf * gv
          gs = (1.0 - alpha_gs) * gs + alpha_gs * gv
        highpass = float(np.clip(gf - gs, -MAX_GEOM_HIGHPASS_MPS, MAX_GEOM_HIGHPASS_MPS))
        d_dot_eff = float(np.clip(d_dot_pos_lp + highpass, -MAX_D_DOT_MPS, MAX_D_DOT_MPS))
      else:
        gf = 0.0
        gs = 0.0
        g_valid = False
        d_dot_eff = float(d_dot_pos)

    if side == "left":
      self._prev_d_left = prev_d
      self._d_dot_pos_left = d_dot_pos
      self._d_dot_pos_lp_left = d_dot_pos_lp
      self._vel_samples_left = vel_samples
      self._geom_fast_left = gf
      self._geom_slow_left = gs
      self._geom_valid_left = g_valid
      self._d_dot_left = d_dot_eff
    else:
      self._prev_d_right = prev_d
      self._d_dot_pos_right = d_dot_pos
      self._d_dot_pos_lp_right = d_dot_pos_lp
      self._vel_samples_right = vel_samples
      self._geom_fast_right = gf
      self._geom_slow_right = gs
      self._geom_valid_right = g_valid
      self._d_dot_right = d_dot_eff

  def reset(self, full: bool = False):
    self.active = False
    self.nudge_active = False
    self.straightening = False
    self.desired_curvature = 0.0
    self.straighten_curvature = 0.0
    self.guided_curvature = 0.0
    self.desired_lat_accel = 0.0
    self.left_line_state = 0
    self.right_line_state = 0
    self.alert = LaneKeepAlert.NONE
    self.road_curvature = 0.0
    self.assist_torque_baseline = 0.0
    self.inward_accel_cap = LKA_MAX_LAT_ACCEL
    self.active_d_err = 0.0
    self.bsd_escalation_active = False
    self._prev_curvature = 0.0
    self._prev_straighten_curvature = 0.0
    self._prev_d_left = None
    self._prev_d_right = None
    self._d_dot_pos_left = 0.0
    self._d_dot_pos_right = 0.0
    self._d_dot_pos_lp_left = 0.0
    self._d_dot_pos_lp_right = 0.0
    self._vel_samples_left = 0
    self._vel_samples_right = 0
    self._geom_fast_left = 0.0
    self._geom_slow_left = 0.0
    self._geom_fast_right = 0.0
    self._geom_slow_right = 0.0
    self._geom_valid_left = False
    self._geom_valid_right = False
    self._d_dot_left = 0.0
    self._d_dot_right = 0.0
    self._dt_since_model = 0.0
    self._ttc_left_timer = 0.0
    self._ttc_right_timer = 0.0
    self._pos_left_timer = 0.0
    self._pos_right_timer = 0.0
    self._override_confirm_timer = 0.0
    self._yield_exit_timer = 0.0
    self._straighten_confirm_timer = 0.0
    self._inward_confirm_timer = 0.0
    self._override_cooldown_left = 0.0
    self._override_cooldown_right = 0.0
    self._left_yellow_hold = 0.0
    self._right_yellow_hold = 0.0
    self._nudge_side = None
    self._straighten_side = None
    self._straighten_entry_timer = 0.0
    self._straighten_timer = 0.0
    self._episode_timer = 0.0
    self._recede_confirm_timer = 0.0
    self._episode_min_d = None
    self._recede_cooldown_left = 0.0
    self._recede_cooldown_right = 0.0
    self._recede_elapsed_left = 0.0
    self._recede_elapsed_right = 0.0
    self._clear_hands_off_tracking()
    self._idle_torque = 0.0
    self._prev_candidate_side = None
    self._opposing_torque_filt = 0.0
    self._entry_curvature = 0.0
    self._peak_curvature = 0.0
    self._entry_side = None
    self._was_active = False
    if full:
      self._speed_armed = False
      self._blinker_cooldown_left = 0.0
      self._blinker_cooldown_right = 0.0
      self._cornering_cooldown = 0.0
      self._left_line_vis = None
      self._right_line_vis = None
      self._left_line_on_timer = 0.0
      self._right_line_on_timer = 0.0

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
    current_curvature: float | None = None,
  ):
    """Run one 100 Hz Layer-1 parallel-line boundary LKA update.

    Openpilot curvature sign convention:
      +curvature (> 0) = RIGHT turn (negative steeringAngleDeg)
      -curvature (< 0) = LEFT turn  (positive steeringAngleDeg)
    """
    if not enabled or lat_active:
      self.reset()
      return

    v_activate = min_activation_speed_mph * CV.MPH_TO_MS
    v_deactivate = max(v_activate - (4.0 * CV.MPH_TO_MS), 12.0 * CV.MPH_TO_MS)
    if not self._speed_armed:
      if v_ego >= v_activate:
        self._speed_armed = True
    elif v_ego < v_deactivate:
      self._speed_armed = False
    if not self._speed_armed:
      self.reset()
      return

    # Turn signal suppression (occupied blind-spot side stays protected)
    any_blinker = bool(left_blinker or right_blinker)
    if any_blinker:
      self._blinker_cooldown_left = POST_BLINKER_COOLDOWN_S
      self._blinker_cooldown_right = POST_BLINKER_COOLDOWN_S
    else:
      self._blinker_cooldown_left = max(0.0, self._blinker_cooldown_left - dt)
      self._blinker_cooldown_right = max(0.0, self._blinker_cooldown_right - dt)
    blinker_suppressed = any_blinker or (self._blinker_cooldown_left > 0.0) or (self._blinker_cooldown_right > 0.0)
    left_blinker_suppressed = blinker_suppressed and not (bool(left_blinker) and bool(left_blindspot))
    right_blinker_suppressed = blinker_suppressed and not (bool(right_blinker) and bool(right_blindspot))
    all_blinkers_suppressed = left_blinker_suppressed and right_blinker_suppressed

    # Cornering suppression gate (>= 30 deg + 1.5s unwind cooldown)
    if abs(steering_angle_deg) >= CORNERING_GATE_ANGLE_DEG:
      self._cornering_cooldown = POST_CORNERING_COOLDOWN_S
    elif self._cornering_cooldown > 0.0:
      self._cornering_cooldown = max(0.0, self._cornering_cooldown - dt)
    steer_suppressed = (abs(steering_angle_deg) >= CORNERING_GATE_ANGLE_DEG) or (self._cornering_cooldown > 0.0)

    # Lane line & road edge perception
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

    both_lines_visible = left_line_visible and right_line_visible
    offset_m = float(np.clip(line_offset_in, -MAX_LINE_OFFSET_IN, MAX_LINE_OFFSET_IN)) * INCH_TO_M
    d_thresh = (STANDARD_LINE_MARGIN_M if both_lines_visible else SINGLE_LINE_MARGIN_M) + offset_m
    ttc_line_prox = STANDARD_TTC_PROX_M if both_lines_visible else SINGLE_LINE_TTC_PROX_M

    left_y = float(model_v2.laneLines[1].y[0]) if len(model_v2.laneLines) > 1 and len(model_v2.laneLines[1].y) > 0 else -1.8
    right_y = float(model_v2.laneLines[2].y[0]) if len(model_v2.laneLines) > 2 and len(model_v2.laneLines[2].y) > 0 else 1.8

    road_edges = getattr(model_v2, "roadEdges", ())
    road_edge_stds = getattr(model_v2, "roadEdgeStds", ())
    left_edge_visible = (
      len(road_edge_stds) > 0 and len(road_edges) > 0 and len(road_edges[0].y) > 0 and
      float(road_edge_stds[0]) <= ROAD_EDGE_MAX_STD
    )
    right_edge_visible = (
      len(road_edge_stds) > 1 and len(road_edges) > 1 and len(road_edges[1].y) > 0 and
      float(road_edge_stds[1]) <= ROAD_EDGE_MAX_STD
    )
    left_edge_y = float(road_edges[0].y[0]) if left_edge_visible else -1.8
    right_edge_y = float(road_edges[1].y[0]) if right_edge_visible else 1.8

    d_left = -left_y - (self.w_half + self.camera_offset)
    d_right = right_y - (self.w_half - self.camera_offset)
    d_left_edge = -left_edge_y - (self.w_half + self.camera_offset) - UNMARKED_EDGE_BUFFER_M
    d_right_edge = right_edge_y - (self.w_half - self.camera_offset) - UNMARKED_EDGE_BUFFER_M

    # Zero-lag complementary lateral velocity updated strictly on 20 Hz modelV2 frames
    self._dt_since_model += max(0.0, dt)
    if model_updated and self._dt_since_model > 0.0:
      dt_m = max(self._dt_since_model, 1e-3)
      self._dt_since_model = 0.0
      slope_left, slope_right, self.road_curvature = _fit_lane_line_geometry(
        model_v2, left_line_visible, right_line_visible
      )
      geom_vel_left = (-float(v_ego) * slope_left) if slope_left is not None else None
      geom_vel_right = (float(v_ego) * slope_right) if slope_right is not None else None
      self._update_side_velocity(visible=left_line_visible, d=d_left, geom_vel=geom_vel_left, dt_m=dt_m, side="left")
      self._update_side_velocity(visible=right_line_visible, d=d_right, geom_vel=geom_vel_right, dt_m=dt_m, side="right")

    if all_blinkers_suppressed:
      self._d_dot_pos_left = 0.0
      self._d_dot_pos_right = 0.0
      self._d_dot_pos_lp_left = 0.0
      self._d_dot_pos_lp_right = 0.0
      self._vel_samples_left = 0
      self._vel_samples_right = 0
      self._geom_fast_left = self._geom_slow_left = 0.0
      self._geom_fast_right = self._geom_slow_right = 0.0
      self._geom_valid_left = self._geom_valid_right = False
      self._d_dot_left = 0.0
      self._d_dot_right = 0.0
      self._prev_d_left = d_left if left_line_visible else None
      self._prev_d_right = d_right if right_line_visible else None

    d_dot_left = self._d_dot_left
    d_dot_right = self._d_dot_right

    ttc_left = max(0.0, d_left) / abs(d_dot_left) if d_dot_left < -MIN_TTC_CLOSING_SPEED_MPS else 99.0
    ttc_right = max(0.0, d_right) / abs(d_dot_right) if d_dot_right < -MIN_TTC_CLOSING_SPEED_MPS else 99.0

    # Curve apex allowance & narrow-lane pinch guard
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
      half_clearance = 0.5 * (d_left + d_right_edge)
      d_thresh_left = min(d_thresh_left, max(-0.06, half_clearance - PINCH_HALF_CLEARANCE_MARGIN_M))
      ttc_prox_left = min(ttc_prox_left, max(0.0, (half_clearance - PINCH_TTC_CLEARANCE_MARGIN_M) - d_thresh_left))
    elif right_line_visible and left_edge_visible:
      half_clearance = 0.5 * (d_left_edge + d_right)
      d_thresh_right = min(d_thresh_right, max(-0.06, half_clearance - PINCH_HALF_CLEARANCE_MARGIN_M))
      ttc_prox_right = min(ttc_prox_right, max(0.0, (half_clearance - PINCH_TTC_CLEARANCE_MARGIN_M) - d_thresh_right))

    eff_ttc_prox_left = ttc_prox_left + (BSD_TTC_PROX_BONUS_M if left_blindspot else 0.0)
    eff_ttc_prox_right = ttc_prox_right + (BSD_TTC_PROX_BONUS_M if right_blindspot else 0.0)
    left_eligible = left_line_visible and left_trigger_quality and not steer_suppressed and not left_blinker_suppressed and not left_apex_suppressed
    right_eligible = right_line_visible and right_trigger_quality and not steer_suppressed and not right_blinker_suppressed and not right_apex_suppressed

    self._ttc_left_timer = (self._ttc_left_timer + dt) if (left_eligible and d_left < (d_thresh_left + eff_ttc_prox_left) and ttc_left < STANDARD_TTC_THRESH_S) else 0.0
    self._ttc_right_timer = (self._ttc_right_timer + dt) if (right_eligible and d_right < (d_thresh_right + eff_ttc_prox_right) and ttc_right < STANDARD_TTC_THRESH_S) else 0.0

    if left_eligible and d_left < d_thresh_left:
      self._pos_left_timer = POS_CONFIRM_TIME_S if (d_left < (d_thresh_left - POS_IMMEDIATE_CROSS_M) or left_blindspot) else (self._pos_left_timer + dt)
    else:
      self._pos_left_timer = 0.0
    if right_eligible and d_right < d_thresh_right:
      self._pos_right_timer = POS_CONFIRM_TIME_S if (d_right < (d_thresh_right - POS_IMMEDIATE_CROSS_M) or right_blindspot) else (self._pos_right_timer + dt)
    else:
      self._pos_right_timer = 0.0

    hands_off_rail = (not torque_unit_nm) and (self._opposing_torque_filt < 35.0) and (not steering_pressed)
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

    left_recede_cap = MAX_DEEP_ENTRY_RECEDE_SPEED_MPS if d_left < (d_thresh_left - POS_IMMEDIATE_CROSS_M) else MAX_ENTRY_RECEDE_SPEED_MPS
    right_recede_cap = MAX_DEEP_ENTRY_RECEDE_SPEED_MPS if d_right < (d_thresh_right - POS_IMMEDIATE_CROSS_M) else MAX_ENTRY_RECEDE_SPEED_MPS
    left_entry_allowed = (self._nudge_side == "left") or (d_dot_left < left_recede_cap)
    right_entry_allowed = (self._nudge_side == "right") or (d_dot_right < right_recede_cap)

    raw_trigger_left_line = (
      left_eligible and left_entry_allowed and
      ((self._nudge_side == "left" and d_left < (d_thresh_left + left_hyst)) or
       self._pos_left_timer >= POS_CONFIRM_TIME_S - 1e-6 or
       self._ttc_left_timer >= TTC_CONFIRM_TIME_S or
       sustain_left_line)
    )
    raw_trigger_right_line = (
      right_eligible and right_entry_allowed and
      ((self._nudge_side == "right" and d_right < (d_thresh_right + right_hyst)) or
       self._pos_right_timer >= POS_CONFIRM_TIME_S - 1e-6 or
       self._ttc_right_timer >= TTC_CONFIRM_TIME_S or
       sustain_right_line)
    )

    # Override & recede cooldown tracking
    if self._override_cooldown_left > 0.0:
      holding_left = (abs(steering_torque) > 0.35) if torque_unit_nm else (steering_torque > OVERRIDE_HOLD_CAN_TORQUE)
      if holding_left:
        self._override_cooldown_left = max(self._override_cooldown_left - dt, 0.35)
      elif not left_line_visible or d_left > d_thresh_left + 0.12:
        self._override_cooldown_left = 0.0
      else:
        self._override_cooldown_left = max(0.0, self._override_cooldown_left - dt)

    if self._override_cooldown_right > 0.0:
      holding_right = (abs(steering_torque) > 0.35) if torque_unit_nm else (steering_torque < -OVERRIDE_HOLD_CAN_TORQUE)
      if holding_right:
        self._override_cooldown_right = max(self._override_cooldown_right - dt, 0.35)
      elif not right_line_visible or d_right > d_thresh_right + 0.12:
        self._override_cooldown_right = 0.0
      else:
        self._override_cooldown_right = max(0.0, self._override_cooldown_right - dt)

    self._recede_cooldown_left, self._recede_elapsed_left = _update_recede_cooldown(
      self._recede_cooldown_left, self._recede_elapsed_left, left_line_visible, d_left, d_thresh_left, d_dot_left, dt
    )
    self._recede_cooldown_right, self._recede_elapsed_right = _update_recede_cooldown(
      self._recede_cooldown_right, self._recede_elapsed_right, right_line_visible, d_right, d_thresh_right, d_dot_right, dt
    )

    if raw_trigger_left_line or self._nudge_side == "left" or self._straighten_side == "left" or self.desired_curvature > ACTIVE_CURVATURE_EPS:
      candidate_side = "left"
    elif raw_trigger_right_line or self._nudge_side == "right" or self._straighten_side == "right" or self.desired_curvature < -ACTIVE_CURVATURE_EPS:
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

    # Driver override: hard ceiling, sustained pillow-yield exit, far-cross exit, inward pause
    opposing_override_thresh = BSD_OVERRIDE_OPPOSING_CAN_TORQUE if bsd_active_side else OVERRIDE_OPPOSING_CAN_TORQUE
    yield_exit_thresh = BSD_YIELD_EXIT_CAN_TORQUE if bsd_active_side else YIELD_EXIT_CAN_TORQUE
    yield_exit_time = BSD_YIELD_EXIT_TIME_S if bsd_active_side else YIELD_EXIT_TIME_S
    far_cross_exit = (
      (candidate_side == "left" and left_line_visible and d_left < FAR_CROSS_EXIT_M) or
      (candidate_side == "right" and right_line_visible and d_right < FAR_CROSS_EXIT_M)
    )
    post_arrest_release = False
    inward_pause = False
    if torque_unit_nm:
      self._override_confirm_timer = 0.0
      self._yield_exit_timer = 0.0
      self._straighten_confirm_timer = 0.0
      self._inward_confirm_timer = 0.0
      driver_override = steering_pressed or abs(steering_torque) > OVERRIDE_TORQUE_THRESHOLD or far_cross_exit
    else:
      if candidate_side == "left":
        torque_exceeded = steering_torque > opposing_override_thresh
        yield_pushing = steering_torque >= yield_exit_thresh
      elif candidate_side == "right":
        torque_exceeded = steering_torque < -opposing_override_thresh
        yield_pushing = steering_torque <= -yield_exit_thresh
      else:
        torque_exceeded = steering_pressed or abs(steering_torque) > opposing_override_thresh
        yield_pushing = False

      self._override_confirm_timer = (self._override_confirm_timer + dt) if torque_exceeded else 0.0
      self._yield_exit_timer = (self._yield_exit_timer + dt) if (self.active and yield_pushing) else 0.0
      if candidate_side is not None:
        driver_override = (
          self._override_confirm_timer >= OVERRIDE_CONFIRM_TIME_S or
          self._yield_exit_timer >= yield_exit_time - 1e-6 or
          far_cross_exit
        )
      else:
        driver_override = torque_exceeded

      if not driver_override and candidate_side is not None:
        left_inward = (candidate_side == "left" and steering_torque < min(0.0, assist_base) - POST_ARREST_INWARD_CAN_TORQUE)
        right_inward = (candidate_side == "right" and steering_torque > max(0.0, assist_base) + POST_ARREST_INWARD_CAN_TORQUE)
        self._inward_confirm_timer = (self._inward_confirm_timer + dt) if (left_inward or right_inward) else 0.0
        inward_pause = self._inward_confirm_timer >= POST_ARREST_CONFIRM_TIME_S
        if not inward_pause and self.active:
          left_straighten = (
            self._episode_timer >= 0.15 and candidate_side == "left" and
            (d_dot_left >= 0.08 or (d_left >= d_thresh_left - 0.02 and d_dot_left >= -0.005)) and
            steering_torque > POST_ARREST_STRAIGHTEN_CAN_TORQUE
          )
          right_straighten = (
            self._episode_timer >= 0.15 and candidate_side == "right" and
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
      self._yield_exit_timer = 0.0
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

    # Hands-on confirmation resets rolling 30s escalation unconditionally
    if (driver_override and candidate_side is not None and not far_cross_exit) or post_arrest_release:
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
      self._hands_on_confirm_timer = (self._hands_on_confirm_timer + dt) if hands_torque else 0.0
      driver_hands_on = self._hands_on_confirm_timer >= HANDS_ON_CONFIRM_TIME_S

    if driver_hands_on:
      self._clear_hands_off_tracking()

    trigger_left_line = raw_trigger_left_line and (self._override_cooldown_left <= 0.0) and (self._recede_cooldown_left <= 0.0)
    trigger_right_line = raw_trigger_right_line and (self._override_cooldown_right <= 0.0) and (self._recede_cooldown_right <= 0.0)

    # Overdamped parallel-line control law
    v2_eff = max(v_ego * v_ego, 25.0)
    if bsd_active_side:
      kp_lat, kd_out, kd_in, accel_cap, curv_cap = BSD_KP_LAT, BSD_KD_OUT_LAT, BSD_KD_IN_LAT, BSD_MAX_LAT_ACCEL, BSD_MAX_DELTA_CURV
    else:
      kp_lat, kd_out, kd_in, accel_cap, curv_cap = LKA_KP_LAT, LKA_KD_OUT_LAT, LKA_KD_IN_LAT, LKA_MAX_LAT_ACCEL, LKA_MAX_DELTA_CURV
    eff_accel_cap = min(accel_cap, curv_cap * v2_eff)
    self.inward_accel_cap = eff_accel_cap

    recede_release = False
    active_nudge_side = None
    if not driver_override and not post_arrest_release and not inward_pause and not self._lockout:
      if trigger_left_line:
        active_nudge_side = "left"
      elif trigger_right_line:
        active_nudge_side = "right"

    is_hands_off = (
      (not torque_unit_nm) and (not bsd_active_side) and
      (self._opposing_torque_filt < 35.0) and (abs(steering_torque) < 40.0) and (not steering_pressed)
    )
    recede_speed = LKA_HANDS_OFF_RECEDE_RELEASE_SPEED_MPS if is_hands_off else LKA_RECEDE_RELEASE_SPEED_MPS
    recede_confirm = LKA_HANDS_OFF_RECEDE_RELEASE_CONFIRM_S if is_hands_off else LKA_RECEDE_RELEASE_CONFIRM_S
    recede_progress = LKA_HANDS_OFF_RECEDE_RELEASE_PROGRESS_M if is_hands_off else LKA_RECEDE_RELEASE_PROGRESS_M
    recede_max_outside = LKA_HANDS_OFF_RECEDE_RELEASE_MAX_OUTSIDE_M if is_hands_off else LKA_RECEDE_RELEASE_MAX_OUTSIDE_M
    near_thresh_recede_speed = 0.12 if is_hands_off else 0.06

    # Phase 2 entry: hands-off recovery with excess inward velocity (never lose episode while Phase 1 unwinds).
    straighten_just_entered = False
    p_side = self._nudge_side or (self._entry_side if self.active else None)
    if (
      is_hands_off and not driver_override and not post_arrest_release and not inward_pause and
      not self._lockout and not steer_suppressed and
      p_side is not None and self._straighten_side is None
    ):
      p_d = d_left if p_side == "left" else d_right
      p_d_dot = d_dot_left if p_side == "left" else d_dot_right
      p_d_thresh = d_thresh_left if p_side == "left" else d_thresh_right
      p_hyst = left_hyst if p_side == "left" else right_hyst
      p_outside_curve = ((1.0 if p_side == "left" else -1.0) * self.road_curvature) >= OUTSIDE_CURVE_RAIL_MIN_CURV
      want_straighten = (
        (not (p_outside_curve and p_d < p_d_thresh + 0.02)) and
        (p_d >= LKA_STRAIGHTEN_MIN_D_M) and
        (p_d_dot > LKA_STRAIGHTEN_ENTRY_D_DOT) and (
          (self._episode_timer >= 0.15 and self._episode_min_d is not None and (p_d - self._episode_min_d) >= 0.03) or
          (p_d > p_d_thresh + p_hyst)
        )
      )
      self._straighten_entry_timer = (self._straighten_entry_timer + dt) if want_straighten else 0.0
      if self._straighten_entry_timer >= LKA_STRAIGHTEN_ENTRY_CONFIRM_S - 1e-6:
        self._straighten_side = p_side
        self._straighten_timer = 0.0
        self._straighten_entry_timer = 0.0
        straighten_just_entered = True
    else:
      self._straighten_entry_timer = 0.0
      if not is_hands_off:
        self._straighten_side = None
        self._straighten_timer = 0.0

    # Phase 2 heading-straightening state machine (gentle capped counter-steer back toward parallel).
    target_straighten = 0.0
    straighten_finished = False
    if self._straighten_side is not None:
      s_side = self._straighten_side
      s_vis = left_line_visible if s_side == "left" else right_line_visible
      s_d = d_left if s_side == "left" else d_right
      s_d_dot = d_dot_left if s_side == "left" else d_dot_right
      s_d_thresh = d_thresh_left if s_side == "left" else d_thresh_right
      s_blinker_sup = left_blinker_suppressed if s_side == "left" else right_blinker_suppressed
      straighten_driver_touch = (
        steering_pressed or
        (abs(steering_torque) >= POST_ARREST_INWARD_CAN_TORQUE if not torque_unit_nm else abs(steering_torque) > OVERRIDE_TORQUE_THRESHOLD)
      )
      if s_vis and ((s_d < s_d_thresh and s_d_dot < -0.02) or (s_d < LKA_STRAIGHTEN_MIN_D_M) or (s_d < s_d_thresh - 0.02 and s_d_dot <= 0.01)):
        # Re-drifted outward or stalled outside the line -> hand back cleanly to Phase 1.
        self._straighten_side = None
        self._straighten_timer = 0.0
        target_straighten = 0.0
      elif (
        not s_vis or s_blinker_sup or steer_suppressed or self._lockout or
        driver_override or inward_pause or post_arrest_release or
        (not straighten_just_entered and straighten_driver_touch) or
        self._straighten_timer >= LKA_STRAIGHTEN_MAX_TIME_S or
        s_d > s_d_thresh + LKA_STRAIGHTEN_MAX_INSIDE_M or
        (not straighten_just_entered and s_d_dot <= LKA_STRAIGHTEN_D_DOT_START and s_d >= s_d_thresh - 0.02)
      ):
        if not driver_override:
          if s_side == "left":
            self._recede_cooldown_left = LKA_RECEDE_RELEASE_COOLDOWN_S
            self._recede_elapsed_left = 0.0
          else:
            self._recede_cooldown_right = LKA_RECEDE_RELEASE_COOLDOWN_S
            self._recede_elapsed_right = 0.0
        self._straighten_side = None
        self._straighten_timer = 0.0
        target_straighten = 0.0
        self._prev_straighten_curvature = 0.0
        self.desired_curvature = 0.0
        self._prev_curvature = 0.0
        straighten_finished = True
      else:
        self._straighten_timer += dt
        target_dd = float(np.interp(s_d, (LKA_STRAIGHTEN_MIN_D_M, 0.08), (0.08, LKA_STRAIGHTEN_D_DOT_START)))
        str_lat = float(np.clip(
          LKA_STRAIGHTEN_KD * max(0.0, s_d_dot - target_dd),
          0.0, min(LKA_STRAIGHTEN_MAX_LAT_ACCEL, LKA_STRAIGHTEN_MAX_DELTA_CURV * v2_eff),
        ))
        target_straighten = float(str_lat / v2_eff)

    skip_recede_release = bool(self._straighten_side is not None or straighten_finished)
    if not skip_recede_release and active_nudge_side is not None and self._nudge_side == active_nudge_side:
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

      cur_outside_curve = ((1.0 if active_nudge_side == "left" else -1.0) * self.road_curvature) >= OUTSIDE_CURVE_RAIL_MIN_CURV
      if (not (is_hands_off and not cur_outside_curve)) and (
        (
          self._recede_confirm_timer >= recede_confirm - 1e-6 and
          (cur_d - self._episode_min_d) >= recede_progress and
          cur_d >= cur_d_thresh - recede_max_outside
        ) or (
          self._episode_timer >= 0.15 and
          cur_d_dot >= near_thresh_recede_speed and
          cur_d >= cur_d_thresh - 0.03 and
          abs(self._prev_curvature) <= ACTIVE_CURVATURE_EPS
        )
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
    elif active_nudge_side is not None and not skip_recede_release:
      self._episode_min_d = d_left if active_nudge_side == "left" else d_right
      self._recede_confirm_timer = 0.0
    elif not skip_recede_release:
      self._episode_min_d = None
      self._recede_confirm_timer = 0.0

    target_curvature = 0.0
    is_left_nudge = False
    is_right_nudge = False
    self.active_d_err = 0.0
    active_d_dot = 0.0

    if (
      not driver_override and not post_arrest_release and not inward_pause and
      not recede_release and not skip_recede_release and
      active_nudge_side is not None and not self._lockout
    ):
      is_left_nudge = active_nudge_side == "left"
      is_right_nudge = active_nudge_side == "right"
      cur_d = d_left if is_left_nudge else d_right
      cur_d_thresh = d_thresh_left if is_left_nudge else d_thresh_right
      cur_hyst = left_hyst if is_left_nudge else right_hyst
      cur_sustain = sustain_left_line if is_left_nudge else sustain_right_line
      cur_sustain_margin = sustain_margin_left if is_left_nudge else sustain_margin_right
      active_d_dot = d_dot_left if is_left_nudge else d_dot_right

      d_lim = cur_d_thresh + cur_hyst
      sustain_err = min(0.02, (cur_d_thresh + cur_sustain_margin) - cur_d) if cur_sustain else 0.0
      d_err = max(0.0, d_lim - cur_d, sustain_err)
      self.active_d_err = max(0.0, cur_d_thresh - cur_d)

      if not bsd_active_side:
        fast_frac = float(np.clip((max(0.0, -active_d_dot) - LKA_FAST_CLOSE_START_MPS) / LKA_FAST_CLOSE_SPAN_MPS, 0.0, 1.0))
        deep_frac = (
          float(np.clip((self.active_d_err - LKA_DEEP_CROSS_START_M) / LKA_DEEP_CROSS_SPAN_M, 0.0, 1.0))
          if (self.active_d_err > LKA_DEEP_CROSS_START_M and active_d_dot < -0.08) else 0.0
        )
        over_line_frac = (
          float(np.clip((-cur_d - LKA_OVER_LINE_CAP_START_M) / LKA_OVER_LINE_CAP_SPAN_M, 0.0, 1.0))
          if (cur_d < -LKA_OVER_LINE_CAP_START_M and active_d_dot <= 0.05) else 0.0
        )
        if fast_frac > 0.0 or deep_frac > 0.0 or over_line_frac > 0.0:
          boost_accel = max(
            fast_frac * LKA_FAST_CLOSE_ACCEL_BONUS,
            deep_frac * LKA_DEEP_CROSS_ACCEL_BONUS,
            over_line_frac * LKA_OVER_LINE_ACCEL_BONUS,
          )
          boost_curv = max(
            fast_frac * LKA_FAST_CLOSE_CURV_BONUS,
            deep_frac * LKA_DEEP_CROSS_CURV_BONUS,
            over_line_frac * LKA_OVER_LINE_CURV_BONUS,
          )
          eff_accel_cap = min(
            min(LKA_STEEP_MAX_LAT_ACCEL, accel_cap + boost_accel),
            min(LKA_STEEP_MAX_DELTA_CURV, curv_cap + boost_curv) * v2_eff,
          )
          self.inward_accel_cap = eff_accel_cap

      outside_curve_active = ((1.0 if is_left_nudge else -1.0) * self.road_curvature) >= OUTSIDE_CURVE_RAIL_MIN_CURV
      if bsd_active_side or (outside_curve_active and cur_d < cur_d_thresh):
        kp_eff = kp_lat
        kd = kd_out if active_d_dot < 0.0 else kd_in
      else:
        in_lane_blend = float(np.clip((cur_d + 0.04) / 0.08, 0.0, 1.0))
        kp_in_lane = kp_lat * float(np.clip(1.0 - max(0.0, active_d_dot) / 0.12, 0.0, 1.0))
        kp_eff = (1.0 - in_lane_blend) * LKA_OVER_LINE_KP_LAT + in_lane_blend * kp_in_lane
        kd_in_eff = (1.0 - in_lane_blend) * LKA_OVER_LINE_KD_IN_LAT + in_lane_blend * kd_in
        kd = kd_out if active_d_dot < 0.0 else kd_in_eff
      raw_lat = kp_eff * d_err - kd * active_d_dot
      rail_hold_lat = min(LKA_RAIL_HOLD_MIN_LAT_ACCEL, max(0.0, (d_lim - cur_d) / 0.10) * LKA_RAIL_HOLD_MIN_LAT_ACCEL)
      cmd_lat = min(eff_accel_cap, max(rail_hold_lat, raw_lat))
      # Positive curvature turns RIGHT away from left lane line; negative turns LEFT away from right line.
      target_curvature = float(cmd_lat / v2_eff) if is_left_nudge else -float(cmd_lat / v2_eff)

    actively_nudging = (is_left_nudge or is_right_nudge) and abs(target_curvature) > 0.0
    self._nudge_side = ("left" if is_left_nudge else "right") if actively_nudging else None
    max_curvature = eff_accel_cap / v2_eff
    target_curvature = float(np.clip(target_curvature, -max_curvature, max_curvature))

    # Rolling 30s hands-off escalation (5s visual / 10s chime / 15s lockout)
    nudge_triggered = is_left_nudge or is_right_nudge
    override_active = driver_override or post_arrest_release or inward_pause or (self._override_cooldown_left > 0.0) or (self._override_cooldown_right > 0.0)
    active_push_step = actively_nudging and not override_active and not self._lockout
    self._episode_timer = (self._episode_timer + dt) if (active_push_step or self.active) else 0.0
    self._record_window_sample(dt, dt if active_push_step else 0.0)

    if not self._lockout:
      if not self._hands_off_warned:
        if self._window_active_dt >= HANDS_OFF_WARN_S - 1e-6:
          self._hands_off_warned = True
          self._hands_off_grace_timer = max(0.0, self._window_active_dt - HANDS_OFF_WARN_S)
      elif self._window_active_dt <= 0.0 and not nudge_triggered:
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
      self.straightening = False
      self.active = False
      self.desired_curvature = 0.0
      self.straighten_curvature = 0.0
      self.guided_curvature = 0.0 if current_curvature is None else float(current_curvature)
      self._prev_curvature = 0.0
      self._prev_straighten_curvature = 0.0
      self.desired_lat_accel = 0.0
      self._nudge_side = None
      self._straighten_side = None
      self._straighten_timer = 0.0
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
      self.active_d_err = 0.0
      self._entry_curvature = 0.0
      self._peak_curvature = 0.0
      self._entry_side = None
      self._was_active = False
      return

    self.nudge_active = bool(actively_nudging and not override_active and not self._lockout)
    self.straightening = bool(self._straighten_side is not None)

    # Asymmetric envelope smoothing (closing-speed adaptive onset, crisp release)
    if override_active or recede_release or straighten_finished:
      self.desired_curvature = 0.0
    else:
      if abs(target_curvature) > abs(self._prev_curvature) and (target_curvature * self._prev_curvature >= 0.0):
        if bsd_active_side:
          tau = BSD_TAU_SMOOTH
        else:
          closing_speed = max(0.0, -active_d_dot) if actively_nudging else 0.0
          tau = float(np.interp(closing_speed, (CLOSING_SPEED_SLOW_MPS, CLOSING_SPEED_FAST_MPS),
                                (TAU_SMOOTH_SLOW, TAU_SMOOTH_FAST)))
      elif actively_nudging and cur_d < 0.02:
        tau = float(np.interp(cur_d, (-0.12, 0.02), (TAU_OVER_LINE_UNWIND, TAU_RELEASE)))
      else:
        tau = TAU_RELEASE
      alpha = float(dt / (tau + dt))
      self.desired_curvature = (1.0 - alpha) * self._prev_curvature + alpha * target_curvature
      if abs(target_curvature) == 0.0 and abs(self.desired_curvature) <= ACTIVE_CURVATURE_EPS:
        self.desired_curvature = 0.0
    self._prev_curvature = self.desired_curvature

    if self.straightening:
      alpha_str = float(dt / (LKA_STRAIGHTEN_TAU + dt))
      self.straighten_curvature = (1.0 - alpha_str) * self._prev_straighten_curvature + alpha_str * target_straighten
    else:
      self.straighten_curvature = 0.0
    self._prev_straighten_curvature = self.straighten_curvature
    self.desired_lat_accel = float(self.desired_curvature * (v_ego * v_ego))

    # Active state & cluster line visibility (>= 1.0s minimum amber hold)
    self.active = bool(self.nudge_active or abs(self.desired_curvature) > ACTIVE_CURVATURE_EPS or self.straightening)
    if self.straightening:
      active_side = self._straighten_side
    elif (is_left_nudge and self.nudge_active) or (self.active and self.desired_curvature > ACTIVE_CURVATURE_EPS):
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
    self.left_line_state = 3 if left_yellow else (1 if (not steer_suppressed and left_line_visible) else 0)
    self.right_line_state = 3 if right_yellow else (1 if (not steer_suppressed and right_line_visible) else 0)

    # Self-contained zero-ratchet guided curvature when caller supplies current_curvature
    if current_curvature is None:
      self.guided_curvature = self.desired_curvature
      self._was_active = self.active
      return

    if self.active:
      if active_side is not None:
        nudge_right = active_side == "left"
      else:
        nudge_right = (self.desired_curvature > 0.0) or (self.desired_curvature == 0.0 and self.left_line_state == 3)
      cur_lka_side = "left" if nudge_right else "right"
      if not self._was_active or self._entry_side != cur_lka_side:
        self._entry_curvature = float(current_curvature)
        self._peak_curvature = float(current_curvature)
        self._entry_side = cur_lka_side
      if is_hands_off and not self.straightening and self.active_d_err > 0.0:
        in_sign = 1.0 if nudge_right else -1.0
        entry_in = in_sign * self._entry_curvature
        if entry_in < 0.0:
          alpha_a = float(dt / (LKA_HANDS_OFF_ANCHOR_ZERO_TAU_S + dt))
          self._entry_curvature = in_sign * (entry_in * (1.0 - alpha_a))
      guided, updated_anchor = compute_lka_guided_curvature(
        current_curvature=float(current_curvature),
        anchor_curvature=self._entry_curvature,
        lka_desired_curvature=self.desired_curvature,
        d_dot=d_dot_left if nudge_right else d_dot_right,
        v_ego=v_ego,
        nudge_right=nudge_right,
        max_inward_accel=self.inward_accel_cap,
        lka_peak_curvature=self._peak_curvature,
        road_curvature=self.road_curvature,
        d_err=self.active_d_err,
        straighten_curvature=self.straighten_curvature,
        allow_outward_anchor_track=not is_hands_off,
      )
      self._entry_curvature = updated_anchor
      if not self.straightening:
        self._peak_curvature = max(self._peak_curvature, guided) if nudge_right else min(self._peak_curvature, guided)
      self.guided_curvature = guided
    else:
      self._entry_curvature = 0.0
      self._peak_curvature = 0.0
      self._entry_side = None
      self.guided_curvature = float(current_curvature)
    self._was_active = self.active
