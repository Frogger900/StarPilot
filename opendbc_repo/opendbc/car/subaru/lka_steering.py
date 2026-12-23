"""EyeSight-style pillowy elastic angle shaper for Subaru angle-steering LKA (SET_3=2)."""
import numpy as np
from opendbc.car.lateral import AngleSteeringLimits, apply_std_steer_angle_limits

LKA_REENGAGE_MAX_STEER_RATE = 25.0

LKA_OVERRIDE_TORQUE_HIGH = 230.0
LKA_OVERRIDE_TORQUE_LOW = 120.0
LKA_CURVE_BASE_TORQUE_MAX = 190.0
LKA_CURVE_ABS_TORQUE_HIGH = 265.0

LKA_BSD_OVERRIDE_TORQUE_HIGH = 275.0
LKA_BSD_OVERRIDE_TORQUE_LOW = 155.0
LKA_BSD_CURVE_ABS_TORQUE_HIGH = 300.0

LKA_PILLOW_BASE_LEAD_DEG = 0.45
LKA_PILLOW_MAX_LEAD_DEG = 0.70
LKA_PILLOW_DEMAND_BP = (1.0, 3.0)
LKA_BSD_PILLOW_LEAD_DEG = 1.15

LKA_YIELD_START_TORQUE = 140.0
LKA_YIELD_LAG_DEG = 1.45
LKA_YIELD_LAG_FLOOR_DEG = 0.75

LKA_BSD_YIELD_START_TORQUE = 195.0
LKA_BSD_YIELD_LAG_DEG = 1.85
LKA_BSD_YIELD_LAG_FLOOR_DEG = 1.10

LKA_ANGLE_LIMITS = AngleSteeringLimits(
  545,
  ([0., 5., 15., 35.], [0.20, 0.14, 0.11, 0.08]),
  ([0., 5., 15., 35.], [0.26, 0.19, 0.15, 0.10]),
)
LKA_HANDS_OFF_ANGLE_LIMITS = AngleSteeringLimits(
  545,
  ([0., 5., 15., 35.], [0.13, 0.09, 0.065, 0.045]),
  ([0., 5., 15., 35.], [0.16, 0.11, 0.080, 0.055]),
)
LKA_ONSET_RAMP_STEP = 0.03
LKA_HANDS_OFF_TORQUE_BP = (25.0, 50.0)
LKA_HANDS_OFF_DEMAND_BP = (1.8, 3.0)
LKA_BSD_ANGLE_LIMITS = AngleSteeringLimits(
  545,
  ([0., 5., 15., 35.], [0.34, 0.26, 0.20, 0.12]),
  ([0., 5., 15., 35.], [0.40, 0.30, 0.24, 0.13]),
)
# Strictly <= 90% of SUBARU_FIXED_ANGLE_STEERING_LIMITS ([0., 5., 35.], [5., .8, .15])
LKA_YIELD_ANGLE_LIMITS = AngleSteeringLimits(
  545,
  ([0., 5., 35.], [4.5, 0.72, 0.13]),
  ([0., 5., 35.], [4.5, 0.72, 0.13]),
)


class SubaruLkaSteeringController:
  """Shapes Subaru LKA angle commands into a pillowy cushion with elastic outward yield."""

  def __init__(self):
    self.idle_torque = 0.0
    self.entry_torque = 0.0
    self.was_nudge = False
    self.rate_ramp = 0.0
    self.yielding = False

  def reset(self) -> None:
    self.idle_torque = 0.0
    self.entry_torque = 0.0
    self.was_nudge = False
    self.rate_ramp = 0.0
    self.yielding = False

  def observe_entry(self, is_lka_mode: bool, is_lka_nudge: bool, raw_torque: float, inward_sign: float) -> None:
    if not is_lka_mode:
      self.reset()
      return
    if not is_lka_nudge:
      self.idle_torque = 0.92 * self.idle_torque + 0.08 * float(raw_torque)
      self.entry_torque = 0.0
      self.was_nudge = False
      return
    if not self.was_nudge:
      if inward_sign < 0.0:
        self.entry_torque = float(np.clip(self.idle_torque, -LKA_CURVE_BASE_TORQUE_MAX, 0.0))
      elif inward_sign > 0.0:
        self.entry_torque = float(np.clip(self.idle_torque, 0.0, LKA_CURVE_BASE_TORQUE_MAX))
      else:
        self.entry_torque = 0.0
      self.was_nudge = True

  @staticmethod
  def override_thresholds(bsd: bool) -> tuple[float, float, float]:
    if bsd:
      return LKA_BSD_OVERRIDE_TORQUE_HIGH, LKA_BSD_OVERRIDE_TORQUE_LOW, LKA_BSD_CURVE_ABS_TORQUE_HIGH
    return LKA_OVERRIDE_TORQUE_HIGH, LKA_OVERRIDE_TORQUE_LOW, LKA_CURVE_ABS_TORQUE_HIGH

  def effective_torque(self, raw_torque: float, *, bsd: bool = False) -> float:
    raw = float(raw_torque)
    high, _, curve_abs_high = self.override_thresholds(bsd)
    base = self.entry_torque
    if base != 0.0 and raw * base > 0.0:
      rel_torque = abs(raw - base)
      return max(rel_torque, abs(raw) - (curve_abs_high - high))
    return abs(raw)

  def opposing_torque(self, raw_torque: float, inward_sign: float) -> float:
    raw = float(raw_torque)
    s = 1.0 if inward_sign > 0.0 else (-1.0 if inward_sign < 0.0 else 0.0)
    if s == 0.0:
      return 0.0
    base = self.entry_torque
    if base != 0.0 and raw * base > 0.0:
      return max(0.0, -s * (raw - base))
    return max(0.0, -s * raw)

  def update(
    self,
    angle_target: float,
    apply_angle_last: float,
    meas_angle: float,
    v_ego_raw: float,
    driver_torque: float,
    angle_active: bool,
    *,
    inward_sign: float,
    bsd: bool = False,
  ) -> float:
    lka_limits = LKA_BSD_ANGLE_LIMITS if bsd else LKA_ANGLE_LIMITS
    if not angle_active:
      self.rate_ramp = 0.0
      self.yielding = False
      return apply_std_steer_angle_limits(angle_target, apply_angle_last, v_ego_raw, meas_angle, False, lka_limits)

    if inward_sign == 0.0:
      self.yielding = False
      raw_angle = apply_std_steer_angle_limits(angle_target, apply_angle_last, v_ego_raw, meas_angle, True, lka_limits)
      self.rate_ramp = min(1.0, self.rate_ramp + (0.08 if bsd else LKA_ONSET_RAMP_STEP))
      ramp_eff = self.rate_ramp if bsd else (self.rate_ramp * self.rate_ramp)
      return apply_angle_last + ramp_eff * (raw_angle - apply_angle_last)

    s = 1.0 if inward_sign > 0.0 else -1.0
    target_in = s * float(angle_target)
    last_in = s * float(apply_angle_last)
    meas_in = s * float(meas_angle)

    if bsd:
      pillow_lead = LKA_BSD_PILLOW_LEAD_DEG
      yield_start, yield_high = LKA_BSD_YIELD_START_TORQUE, LKA_BSD_OVERRIDE_TORQUE_HIGH
      lag_start, lag_floor = LKA_BSD_YIELD_LAG_DEG, LKA_BSD_YIELD_LAG_FLOOR_DEG
    else:
      demand_deg = max(0.0, target_in - meas_in)
      pillow_lead = float(np.interp(demand_deg, LKA_PILLOW_DEMAND_BP, (LKA_PILLOW_BASE_LEAD_DEG, LKA_PILLOW_MAX_LEAD_DEG)))
      yield_start, yield_high = LKA_YIELD_START_TORQUE, LKA_OVERRIDE_TORQUE_HIGH
      lag_start, lag_floor = LKA_YIELD_LAG_DEG, LKA_YIELD_LAG_FLOOR_DEG

    # Cap active inward pull to a gentle pillow lead without collapsing an already-built wall.
    pull_cap_in = max(last_in, meas_in + pillow_lead)
    shaped_in = min(target_in, pull_cap_in)

    # Elastic cushion + smooth outward yield behind the driver's hands past yield_lag.
    opp_trq = self.opposing_torque(driver_torque, s)
    yield_lag = float(np.interp(opp_trq, (yield_start, yield_high), (lag_start, lag_floor)))
    yield_cap_in = meas_in + yield_lag
    is_yielding = bool(last_in > yield_cap_in + 1e-4)
    if shaped_in > yield_cap_in:
      shaped_in = yield_cap_in
    elif not is_yielding:
      str_floor_in = min(last_in, meas_in - LKA_PILLOW_BASE_LEAD_DEG)
      if shaped_in < str_floor_in:
        shaped_in = str_floor_in

    self.yielding = is_yielding
    shaped_target = s * shaped_in

    if is_yielding:
      self.rate_ramp = 1.0
      return apply_std_steer_angle_limits(shaped_target, apply_angle_last, v_ego_raw, meas_angle, True, LKA_YIELD_ANGLE_LIMITS)

    if bsd:
      raw_angle = apply_std_steer_angle_limits(shaped_target, apply_angle_last, v_ego_raw, meas_angle, True, lka_limits)
      self.rate_ramp = min(1.0, self.rate_ramp + 0.08)
      return apply_angle_last + self.rate_ramp * (raw_angle - apply_angle_last)

    ho_trq_blend = float(np.clip(
      (abs(float(driver_torque)) - LKA_HANDS_OFF_TORQUE_BP[0]) /
      (LKA_HANDS_OFF_TORQUE_BP[1] - LKA_HANDS_OFF_TORQUE_BP[0]),
      0.0, 1.0,
    ))
    ho_dem_blend = float(np.clip(
      (demand_deg - LKA_HANDS_OFF_DEMAND_BP[0]) /
      (LKA_HANDS_OFF_DEMAND_BP[1] - LKA_HANDS_OFF_DEMAND_BP[0]),
      0.0, 1.0,
    ))
    full_rate_blend = max(ho_trq_blend, ho_dem_blend)
    raw_full = apply_std_steer_angle_limits(shaped_target, apply_angle_last, v_ego_raw, meas_angle, True, lka_limits)
    raw_soft = apply_std_steer_angle_limits(shaped_target, apply_angle_last, v_ego_raw, meas_angle, True, LKA_HANDS_OFF_ANGLE_LIMITS)
    raw_angle = raw_soft + full_rate_blend * (raw_full - raw_soft)
    self.rate_ramp = min(1.0, self.rate_ramp + LKA_ONSET_RAMP_STEP)
    ramp_eff = self.rate_ramp * self.rate_ramp
    return apply_angle_last + ramp_eff * (raw_angle - apply_angle_last)
