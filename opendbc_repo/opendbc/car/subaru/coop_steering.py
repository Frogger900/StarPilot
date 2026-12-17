"""EyeSight-style cooperative steering for supported angle Subarus."""
import numpy as np

DT_LAT_CTRL = 0.02
COOP_TORQUE_DEADZONE = 55.0
COOP_TORQUE_FULL_BLEND = 150.0
COOP_RESISTANCE_LAG_DEG = 1.50
COOP_RESISTANCE_LAG_FLOOR_DEG = 0.85
COOP_UNWIND_LEAD_DEG = 0.65
COOP_LAG_TAPER_START_TORQUE = 220.0
COOP_LAG_TAPER_END_TORQUE = 295.0
COOP_ENTRY_INSTANT_TORQUE = 110.0
COOP_ENTRY_DEBOUNCE_FRAMES = 3
COOP_TURN_INERTIA_MIN_RATE_DEG_S = 15.0
COOP_TURN_INERTIA_RATE_GAIN = 0.5
COOP_TURN_INERTIA_MAX_MARGIN = 35.0
COOP_RESUME_RAMP_ACCEL_DEG_S2 = 36.0
COOP_RESUME_RAMP_ACCEL_BP = (10.0, 20.0)
COOP_RESUME_RAMP_ACCEL_V = (50.0, 36.0)
COOP_RESUME_MAX_RATE_BP = (5.0, 15.0, 25.0, 35.0)
COOP_RESUME_MAX_RATE_V = (28.0, 16.5, 10.0, 6.5)
COOP_RESUME_MAX_LEAD_DEG = 1.50
COOP_RESUME_DONE_ERR_DEG = 0.25
COOP_MODEL_ASSIST_RAMP_ACCEL_DEG_S2 = 22.0
COOP_MODEL_ASSIST_MAX_LEAD_DEG = 1.0
COOP_MODEL_ASSIST_MAX_RATE_BP = (5.0, 15.0, 25.0, 35.0)
COOP_MODEL_ASSIST_MAX_RATE_V = (25.0, 18.0, 12.0, 8.0)

COOP_OVERRIDE_TORQUE_HIGH_LEGACY = 300.0
COOP_OVERRIDE_TORQUE_LOW_LEGACY = 195.0
COOP_OVERRIDE_TORQUE_HIGH_SIBLING = 210.0
COOP_OVERRIDE_TORQUE_LOW_SIBLING = 130.0
COOP_REENGAGE_MAX_STEER_RATE = 8.0
COOP_REENGAGE_MAX_RATE_BP = (15.0, 25.0, 35.0)
COOP_REENGAGE_MAX_RATE_V = (24.0, 14.0, 8.0)


def eligible(cp) -> bool:
  from opendbc.car.subaru.stock_aol import qualified
  from opendbc.car.subaru.values import CAR, FROGGER_ANGLE_SIBLINGS
  return bool(qualified(cp) and cp.carFingerprint in FROGGER_ANGLE_SIBLINGS | {CAR.SUBARU_LEGACY_2025})


def selected(cp) -> bool:
  from opendbc.car.subaru.values import SubaruFlags
  return bool(eligible(cp) and cp.flags & SubaruFlags.COOP_STEERING)


def prepare(cp, enabled: bool):
  from opendbc.car.subaru.values import SubaruFlags
  if eligible(cp):
    cp.flags &= ~int(SubaruFlags.COOP_STEERING)
    if enabled:
      cp.flags |= int(SubaruFlags.COOP_STEERING)
  return cp


class SubaruCoopSteeringController:
  """Modifies the desired steering angle in response to light-to-moderate driver torque."""

  def __init__(self):
    self.coop_active = False
    self.blending_back = False
    self.resume_rate_deg_s = 0.0
    self.model_assist_sign = 0.0
    self.entry_frames = 0
    self.was_active = False

  def reset(self) -> None:
    self.coop_active = False
    self.blending_back = False
    self.resume_rate_deg_s = 0.0
    self.model_assist_sign = 0.0
    self.entry_frames = 0
    self.was_active = False

  def _step_return(
    self,
    desired: float,
    current: float,
    v_ego: float,
    steer_rate: float,
    ret_sign: float,
  ) -> float:
    if self.model_assist_sign != ret_sign:
      self.resume_rate_deg_s = 0.0
      self.model_assist_sign = ret_sign
    ramp_accel = float(np.interp(float(v_ego), COOP_RESUME_RAMP_ACCEL_BP, COOP_RESUME_RAMP_ACCEL_V))
    max_rate = float(np.interp(float(v_ego), COOP_RESUME_MAX_RATE_BP, COOP_RESUME_MAX_RATE_V))
    # Seed return velocity from wheel rate if the wheel is already unwinding toward desired.
    self.resume_rate_deg_s = min(
      max_rate,
      max(self.resume_rate_deg_s + ramp_accel * DT_LAT_CTRL, ret_sign * float(steer_rate)),
    )
    max_step = self.resume_rate_deg_s * DT_LAT_CTRL
    return float(np.clip(desired, current - max_step, current + max_step))

  def update(
    self,
    model_angle: float,
    apply_angle_last: float,
    meas_angle: float,
    driver_torque: float,
    angle_active: bool,
    *,
    enabled: bool,
    max_angle: float,
    v_ego: float = 0.0,
    steer_rate: float = 0.0,
  ) -> float:
    if not enabled or not angle_active:
      self.reset()
      return float(model_angle)

    model_angle = float(model_angle)
    apply_angle_last = float(apply_angle_last)
    meas_angle = float(meas_angle)
    abs_trq = abs(float(driver_torque))
    steer_rate = float(steer_rate)

    if abs_trq > COOP_TORQUE_DEADZONE:
      if (not self.coop_active and abs_trq < COOP_ENTRY_INSTANT_TORQUE and
          abs(steer_rate) > COOP_TURN_INERTIA_MIN_RATE_DEG_S and
          driver_torque * steer_rate < 0.0):
        entry_threshold = COOP_TORQUE_DEADZONE + min(
          COOP_TURN_INERTIA_MAX_MARGIN,
          COOP_TURN_INERTIA_RATE_GAIN * abs(steer_rate),
        )
        if abs_trq > entry_threshold:
          self.entry_frames += 1
        else:
          self.entry_frames = 0
        if self.entry_frames < COOP_ENTRY_DEBOUNCE_FRAMES:
          abs_trq = 0.0
      else:
        self.entry_frames = 0
    else:
      self.entry_frames = 0

    if abs_trq > COOP_TORQUE_DEADZONE:
      sign = 1.0 if driver_torque > 0.0 else -1.0
      blend = min(1.0, (abs_trq - COOP_TORQUE_DEADZONE) / (COOP_TORQUE_FULL_BLEND - COOP_TORQUE_DEADZONE))
      lag = float(np.interp(
        abs_trq,
        (COOP_LAG_TAPER_START_TORQUE, COOP_LAG_TAPER_END_TORQUE),
        (COOP_RESISTANCE_LAG_DEG, COOP_RESISTANCE_LAG_FLOOR_DEG),
      ))
      follow_angle = meas_angle - sign * lag

      # Elastic spring co-op: track driver pushes beyond lag, immediately glide back toward
      # model_angle (bounded by spring lag) whenever the driver eases off or holds steady,
      # and smoothly track same-side caster unwinds once the wheel unwinds past the lead band.
      returning_spring = False
      if sign * (follow_angle - apply_angle_last) > 0.0:
        follow_target = apply_angle_last + blend * (follow_angle - apply_angle_last)
      elif sign * (model_angle - apply_angle_last) < 0.0:
        spring_target = max(model_angle, follow_angle) if sign > 0.0 else min(model_angle, follow_angle)
        if sign * (spring_target - apply_angle_last) < 0.0:
          follow_target = self._step_return(spring_target, apply_angle_last, v_ego, steer_rate, -sign)
          returning_spring = True
        else:
          follow_target = apply_angle_last
      elif sign * (apply_angle_last - meas_angle) > COOP_UNWIND_LEAD_DEG:
        if sign * (model_angle - apply_angle_last) > 0.0:
          # model_assist below bounds lead to COOP_MODEL_ASSIST_MAX_LEAD_DEG without flipping model_assist_sign.
          follow_target = apply_angle_last
        else:
          follow_target = self._step_return(meas_angle + sign * COOP_UNWIND_LEAD_DEG, apply_angle_last, v_ego, steer_rate, -sign)
          returning_spring = True
      else:
        follow_target = apply_angle_last

      # If the model commands further in the driver's push direction, allow smooth cooperative assist
      # bounded in both slew rate and lead ahead of meas_angle so crossing the deadzone at low speeds
      # can never jump straight to a distant model_angle and excite steering-wheel shaking.
      if sign * (model_angle - follow_target) > 0.0:
        if self.model_assist_sign != sign:
          self.resume_rate_deg_s = 0.0
          self.model_assist_sign = sign
        max_assist_rate = float(np.interp(float(v_ego), COOP_MODEL_ASSIST_MAX_RATE_BP, COOP_MODEL_ASSIST_MAX_RATE_V))
        self.resume_rate_deg_s = min(
          max_assist_rate,
          self.resume_rate_deg_s + COOP_MODEL_ASSIST_RAMP_ACCEL_DEG_S2 * DT_LAT_CTRL,
        )
        max_model_step = self.resume_rate_deg_s * DT_LAT_CTRL
        desired_model = (
          min(model_angle, meas_angle + COOP_MODEL_ASSIST_MAX_LEAD_DEG)
          if sign > 0.0
          else max(model_angle, meas_angle - COOP_MODEL_ASSIST_MAX_LEAD_DEG)
        )
        model_target = float(np.clip(desired_model, apply_angle_last - max_model_step, apply_angle_last + max_model_step))
        target = max(model_target, follow_target) if sign > 0.0 else min(model_target, follow_target)
      else:
        if not returning_spring:
          self.resume_rate_deg_s = 0.0
          self.model_assist_sign = 0.0
        target = follow_target

      target = float(np.clip(target, -max_angle, max_angle))
      self.coop_active = True
      self.blending_back = False
      self.was_active = True
      return target

    if self.coop_active or not self.was_active:
      self.coop_active = False
      if abs(model_angle - apply_angle_last) > COOP_RESUME_DONE_ERR_DEG:
        self.blending_back = True
        ret_sign = 1.0 if model_angle > apply_angle_last else -1.0
        if self.model_assist_sign != ret_sign:
          self.resume_rate_deg_s = 0.0
          self.model_assist_sign = ret_sign
      else:
        self.resume_rate_deg_s = 0.0
        self.model_assist_sign = 0.0

    if self.blending_back:
      diff = model_angle - apply_angle_last
      if diff == 0.0:
        self.blending_back = False
        self.resume_rate_deg_s = 0.0
        self.model_assist_sign = 0.0
        target = float(np.clip(model_angle, -max_angle, max_angle))
      else:
        ret_sign = 1.0 if diff > 0.0 else -1.0
        stepped = self._step_return(model_angle, apply_angle_last, v_ego, steer_rate, ret_sign)
        if ret_sign > 0.0:
          lead_cap = max(apply_angle_last, meas_angle + COOP_RESUME_MAX_LEAD_DEG)
          target = min(stepped, lead_cap)
          if target < stepped:
            self.resume_rate_deg_s = abs(target - apply_angle_last) / DT_LAT_CTRL
          if meas_angle > target:
            target = min(model_angle, meas_angle)
        else:
          lead_cap = min(apply_angle_last, meas_angle - COOP_RESUME_MAX_LEAD_DEG)
          target = max(stepped, lead_cap)
          if target > stepped:
            self.resume_rate_deg_s = abs(target - apply_angle_last) / DT_LAT_CTRL
          if meas_angle < target:
            target = max(model_angle, meas_angle)
        target = float(np.clip(target, -max_angle, max_angle))
        if abs(model_angle - target) <= COOP_RESUME_DONE_ERR_DEG:
          self.blending_back = False
          self.resume_rate_deg_s = 0.0
          self.model_assist_sign = 0.0
    else:
      self.resume_rate_deg_s = 0.0
      self.model_assist_sign = 0.0
      target = float(np.clip(model_angle, -max_angle, max_angle))

    self.was_active = True
    return target
