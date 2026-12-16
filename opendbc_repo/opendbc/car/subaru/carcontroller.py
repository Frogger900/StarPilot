import numpy as np
from opendbc.can import CANPacker
from opendbc.car import Bus, DT_CTRL, make_tester_present_msg, structs
from opendbc.car.common.filter_simple import FirstOrderFilter
from opendbc.car.lateral import (AngleSteeringLimits, apply_driver_steer_torque_limits, apply_std_steer_angle_limits,
                                apply_steer_angle_limits_vm, common_fault_avoidance)
from opendbc.car.interfaces import CarControllerBase
from opendbc.car.subaru import subarucan
from opendbc.car.subaru.coop_steering import (COOP_OVERRIDE_TORQUE_HIGH_LEGACY, COOP_OVERRIDE_TORQUE_HIGH_SIBLING,
                                              COOP_OVERRIDE_TORQUE_LOW_LEGACY, COOP_OVERRIDE_TORQUE_LOW_SIBLING,
                                              COOP_REENGAGE_MAX_RATE_BP, COOP_REENGAGE_MAX_RATE_V,
                                              COOP_TORQUE_DEADZONE,
                                              SubaruCoopSteeringController, selected as subaru_coop_selected)
from opendbc.car.subaru.jacobw_angle import MAX_ANGLE as JACOBW_MAX_ANGLE, filter_angle as jacobw_filter_angle, limit_angle as jacobw_limit_angle
from opendbc.car.subaru.stock_aol import qualified as subaru_aol_qualified
from opendbc.car.subaru.values import CAR, FROGGER_ANGLE_SIBLINGS, SUBARU_LKA_CARS, DBC, GLOBAL_ES_ADDR, CanBus, CarControllerParams, SubaruFlags
from opendbc.car.vehicle_model import VehicleModel

# FIXME: These limits aren't exact. The real limit is more than likely over a larger time period and
# involves the total steering angle change rather than rate, but these limits work well for now
MAX_STEER_RATE = 25  # deg/s
MAX_STEER_RATE_FRAMES = 7  # tx control frames needed before torque can be cut
CROSSTREK_ALPHA_ACCEL_RISE_PER_COMMAND = 1.0 * 5 * DT_CTRL
CROSSTREK_ALPHA_ENGINE_BRAKE_PRESSURE = 70
GEN2_ANGLE_PORTS = frozenset((CAR.SUBARU_CROSSTREK_2025, CAR.SUBARU_IMPREZA_2025, CAR.SUBARU_LEGACY_2025,
                               CAR.SUBARU_ASCENT_2023, CAR.SUBARU_FORESTER_2022, CAR.SUBARU_OUTBACK_2023))

_LKA_REENGAGE_MAX_STEER_RATE = 25.0
_LKA_OVERRIDE_TORQUE_HIGH = 175
_LKA_OVERRIDE_TORQUE_LOW = 110
_LKA_CURVE_BASE_TORQUE_MAX = 190.0
_LKA_CURVE_ABS_TORQUE_HIGH = 235.0
_LKA_ANGLE_LIMITS = AngleSteeringLimits(
  545,
  ([0., 5., 15., 35.], [0.24, 0.18, 0.14, 0.09]),  # ~4.1 to 8.6 deg/s smooth LKA nudge onset
  ([0., 5., 15., 35.], [0.30, 0.22, 0.17, 0.11]),  # smooth unwind back to live wheel angle
)
_LKA_BSD_OVERRIDE_TORQUE_HIGH = 245
_LKA_BSD_OVERRIDE_TORQUE_LOW = 150
_LKA_BSD_CURVE_ABS_TORQUE_HIGH = 280.0
_LKA_BSD_ANGLE_LIMITS = AngleSteeringLimits(
  545,
  ([0., 5., 15., 35.], [0.34, 0.26, 0.20, 0.12]),  # firmer blind-spot escalation within Panda limits
  ([0., 5., 15., 35.], [0.40, 0.30, 0.24, 0.13]),
)


class CarController(CarControllerBase):
  def __init__(self, dbc_names, CP):
    super().__init__(dbc_names, CP)
    from opendbc.car.subaru.startup import selected, StopStartRequest
    self.stop_start = StopStartRequest() if selected(CP) else None
    from opendbc.car.subaru.avh import selected as avh_selected, AvhStartup
    self.avh_startup = AvhStartup() if avh_selected(CP) else None
    self.apply_torque_last = 0
    self.crosstrek_alpha = CP.carFingerprint == CAR.SUBARU_CROSSTREK_2018 and CP.openpilotLongitudinalControl
    self.crosstrek_alpha_accel = 0.0
    self.angle_filter = (FirstOrderFilter(0.0, 0.3, DT_CTRL)
                         if CP.carFingerprint in (CAR.SUBARU_CROSSTREK_2025, CAR.SUBARU_IMPREZA_2025, CAR.SUBARU_LEGACY_2025)
                         else None)
    self.apply_angle_last = 0.
    self.angle_was_active = False
    self.angle_override_frames = 0
    self.coop_lag_frames = 0
    self.eps_stall_count = 0
    self.ascent_angle_initialized = False
    self.ascent_es_distance_counter_last = None
    self.ascent_lkas_alert_counter_last = None
    self.lka_chime_alert_last = structs.CarControl.HUDControl.AudibleAlert.none
    self.lka_chime_pulse_ticks = 0
    self.aol_non_drive_ticks = 0
    self.aol_low_speed_drop_ticks = 0
    self.aol_dash_green_last = False
    self.aol_unlatched_drive_ticks = 0
    self.aol_unlatched_chime_fired = False
    self.aol_unlatched_chime_frames = 0
    self.aol_unlatched_chime_ticks = 0
    self.left_depart_latched = False
    self.right_depart_latched = False
    self.angle_driver_override = False
    self.angle_handoff_active = False
    self.lka_idle_torque = 0.0
    self.lka_entry_torque = 0.0
    self.lka_was_nudge = False
    self.lka_rate_ramp = 0.0
    self.coop_enabled = subaru_coop_selected(CP)
    self.coop_steer = SubaruCoopSteeringController()
    self.VM = VehicleModel(CP) if CP.carFingerprint in GEN2_ANGLE_PORTS else None

    from opendbc.car.subaru.sng import StopAndGo
    self.sng_owner = StopAndGo()
    self.sng_command_ns = 0
    self.sng_sent_sources = {}
    self.sng_pulse_ns = 0
    self.sng_stationary_since_ns = 0
    self.software_cruise_command = 0
    self.software_cruise_command_ns = 0
    self.software_cruise_sent_source = 0
    self.software_cruise_last_frame = -10
    self.software_cruise_last_send_ns = 0
    self.cruise_button_prev = 0
    self.steer_rate_counter = 0

    self.p = CarControllerParams(CP)
    self.packer = CANPacker(DBC[CP.carFingerprint][Bus.pt])

  def angle_active(self, CS, available, lka_nudge=False, apply_angle=None, coop_active=False, lka_bsd=False):
    if not available:
      self.angle_driver_override = False
      self.angle_override_frames = 0
      self.angle_handoff_active = False
      return False
    if lka_nudge:
      if lka_bsd:
        high, low = (_LKA_BSD_OVERRIDE_TORQUE_HIGH, _LKA_BSD_OVERRIDE_TORQUE_LOW)
        curve_abs_high = _LKA_BSD_CURVE_ABS_TORQUE_HIGH
      else:
        high, low = (_LKA_OVERRIDE_TORQUE_HIGH, _LKA_OVERRIDE_TORQUE_LOW)
        curve_abs_high = _LKA_CURVE_ABS_TORQUE_HIGH
      reengage_max_rate = _LKA_REENGAGE_MAX_STEER_RATE
    elif coop_active:
      high, low = ((COOP_OVERRIDE_TORQUE_HIGH_SIBLING, COOP_OVERRIDE_TORQUE_LOW_SIBLING)
                   if self.CP.carFingerprint in FROGGER_ANGLE_SIBLINGS
                   else (COOP_OVERRIDE_TORQUE_HIGH_LEGACY, COOP_OVERRIDE_TORQUE_LOW_LEGACY))
      curve_abs_high = 0.0
      reengage_max_rate = float(np.interp(CS.out.vEgo, COOP_REENGAGE_MAX_RATE_BP, COOP_REENGAGE_MAX_RATE_V))
    else:
      high, low = (150, 100) if self.CP.carFingerprint in (CAR.SUBARU_CROSSTREK_2025, CAR.SUBARU_IMPREZA_2025) else (200, 150)
      curve_abs_high = 0.0
      reengage_max_rate = 2.0
    raw_torque = float(CS.out.steeringTorque)
    assist_base = self.lka_entry_torque if lka_nudge else 0.0
    if assist_base != 0.0 and raw_torque * assist_base > 0.0:
      rel_torque = abs(raw_torque - assist_base)
      # Enforce relative delta against entry curve-hold plus an absolute EPS ceiling.
      torque = max(rel_torque, abs(raw_torque) - (curve_abs_high - high))
    else:
      torque = abs(raw_torque)
    if self.angle_driver_override:
      if torque < low:
        self.angle_driver_override = False
    elif torque > high:
      self.angle_override_frames += 1
      if self.angle_override_frames >= 2:
        self.angle_driver_override = True
        self.angle_override_frames = 0
    else:
      self.angle_override_frames = 0
    if self.angle_driver_override:
      self.angle_handoff_active = True
      return False
    if self.angle_handoff_active:
      if abs(CS.out.steeringRateDeg) <= reengage_max_rate:
        self.angle_handoff_active = False
      return False
    if not self.angle_was_active and abs(CS.out.steeringRateDeg) > reengage_max_rate:
      self.angle_handoff_active = True
      return False
    return True

  @staticmethod
  def _subaru_effective_lateral_off(CS, CC) -> bool:
    if bool(getattr(CS, "aol_enabled", True)):
      return bool(getattr(CS, "lateral_off", False))
    if bool(CC.enabled):
      return False
    if bool(getattr(CS, "lka_enabled", False)):
      return bool(getattr(CS, "lateral_off", False))
    return True

  def _update_lka_chime_pulse(self, hud_control) -> bool:
    VisualAlert = structs.CarControl.HUDControl.VisualAlert
    AudibleAlert = structs.CarControl.HUDControl.AudibleAlert
    audible = hud_control.audibleAlert
    if hud_control.visualAlert == VisualAlert.steerRequired and audible in (AudibleAlert.warningSoft, AudibleAlert.warningImmediate):
      if audible != self.lka_chime_alert_last:
        self.lka_chime_pulse_ticks = 0
        self.lka_chime_alert_last = audible
      if audible == AudibleAlert.warningSoft:
        pulse_on = (self.lka_chime_pulse_ticks % 200) < 140
      else:
        pulse_on = (self.lka_chime_pulse_ticks % 300) < 220
      self.lka_chime_pulse_ticks += 1
      return pulse_on
    self.lka_chime_alert_last = AudibleAlert.none
    self.lka_chime_pulse_ticks = 0
    return True

  def _subaru_aol_dash_green(self, hud_control, CS, cruise_available: bool, lka_mode: bool, lateral_off: bool) -> bool:
    if (
      lka_mode or lateral_off or not cruise_available or
      bool(getattr(CS, "cruise_soft_disable", False)) or
      CS.out.steerFaultTemporary or CS.out.steerFaultPermanent
    ):
      self.aol_non_drive_ticks = 0
      self.aol_low_speed_drop_ticks = 0
      self.aol_dash_green_last = False
      return False
    Gear = structs.CarState.GearShifter
    if CS.out.gearShifter == Gear.park:
      self.aol_non_drive_ticks = 0
      self.aol_low_speed_drop_ticks = 0
      green = bool(hud_control.lanesVisible)
      self.aol_dash_green_last = green
      return green
    if CS.out.gearShifter in (Gear.drive, Gear.manumatic):
      self.aol_non_drive_ticks = 0
      coop_standstill_crank = bool(
        self.coop_enabled and (
          abs(CS.out.steeringRateDeg) > 15.0 or
          abs(CS.out.steeringTorque) >= 120.0
        )
      )
      standstill_angle_blocked = abs(CS.out.steeringAngleDeg) > 180.0
      standstill_override = (
        (not self.coop_enabled and bool(CS.out.steeringPressed)) or
        coop_standstill_crank or
        standstill_angle_blocked or
        self.angle_driver_override or self.angle_handoff_active
      )
      stationary_aol_green = bool(
        hud_control.lanesVisible and
        (CS.out.standstill or CS.out.vEgoRaw <= 0.44704) and
        not standstill_override
      )
      active_green = bool(self.angle_was_active or stationary_aol_green)
      if active_green:
        self.aol_low_speed_drop_ticks = 0
        self.aol_dash_green_last = True
        return True
      # Bridge brief low-speed stop-and-go handoff/IPC gaps while lanes remain visible.
      if (
        self.aol_dash_green_last and
        hud_control.lanesVisible and
        CS.out.vEgoRaw <= 1.5 and
        not standstill_override and
        self.aol_low_speed_drop_ticks < 30
      ):
        self.aol_low_speed_drop_ticks += 1
        self.aol_dash_green_last = True
        return True
      self.aol_low_speed_drop_ticks = 0
      self.aol_dash_green_last = False
      return False
    self.aol_low_speed_drop_ticks = 0
    self.aol_non_drive_ticks += 1
    if self.aol_non_drive_ticks >= 80:
      self.aol_dash_green_last = False
      return False
    return self.aol_dash_green_last

  def _update_aol_unlatched_ux(self, CC, CS, *, frogger_hud: bool, lka_supported: bool) -> tuple[bool, bool]:
    Gear = structs.CarState.GearShifter
    if (
      not frogger_hud or
      not bool(getattr(CS, "aol_unlatched", False)) or
      not CS.out.cruiseState.available or
      CS.out.cruiseState.enabled or
      CC.enabled or
      CS.out.gearShifter == Gear.park
    ):
      self.aol_unlatched_drive_ticks = 0
      self.aol_unlatched_chime_fired = False
      self.aol_unlatched_chime_frames = 0
      self.aol_unlatched_chime_ticks = 0
      return False, False

    in_drive = CS.out.gearShifter in (Gear.drive, Gear.manumatic)
    lateral_off = self._subaru_effective_lateral_off(CS, CC)
    can_warn = (
      in_drive and not lateral_off and
      not CS.out.steerFaultTemporary and not CS.out.steerFaultPermanent and not CS.out.accFaulted
    )
    if not can_warn:
      self.aol_unlatched_drive_ticks = 0
      self.aol_unlatched_chime_frames = 0
      self.aol_unlatched_chime_ticks = 0
      return False, False

    self.aol_unlatched_drive_ticks = min(40, self.aol_unlatched_drive_ticks + 1)
    if self.aol_unlatched_drive_ticks < 40:
      return False, False

    if not self.aol_unlatched_chime_fired:
      self.aol_unlatched_chime_fired = True
      self.aol_unlatched_chime_frames = 3
      self.aol_unlatched_chime_ticks = 50

    chime_active = self.aol_unlatched_chime_frames > 0 and self.aol_unlatched_chime_ticks > 0
    if self.aol_unlatched_chime_ticks > 0:
      self.aol_unlatched_chime_ticks -= 1
    return True, chime_active

  def _ascent_lkas_alert(self, CC, CS, chime_pulse_on: bool = True, unlatched_chime: bool = False):
    if (self.CP.carFingerprint not in FROGGER_ANGLE_SIBLINGS | {CAR.SUBARU_ASCENT_2023, CAR.SUBARU_LEGACY_2025} or
        not self.CP.flags & SubaruFlags.ASCENT_LKAS_ALERT):
      return None
    dat = CS.es_lkas_alert_dat
    frogger_hud = self.CP.carFingerprint != CAR.SUBARU_ASCENT_2023
    is_lka_mode = self.CP.carFingerprint in SUBARU_LKA_CARS and bool(getattr(CS, "lka_armed", False))
    lateral_active = self.angle_was_active and CC.latActive and (
      CC.enabled or subaru_aol_qualified(self.CP, marked_only=True) or is_lka_mode
    )
    if frogger_hud:
      armed = CS.out.cruiseState.available and not bool(getattr(CS, "cruise_soft_disable", False))
      if self.CP.openpilotLongitudinalControl:
        acc_lead_visible = bool(CC.longActive and not CS.out.gasPressed and CC.hudControl.leadVisible)
      else:
        dashstatus_msg = getattr(CS, "es_dashstatus_msg", None)
        if dashstatus_msg and ("Cruise_Activated_Dash" in dashstatus_msg or "Cruise_State" in dashstatus_msg):
          cruise_active = bool(
            dashstatus_msg.get("Cruise_Activated_Dash", 0) and
            dashstatus_msg.get("Cruise_State", 1) != 2 and
            not CS.out.gasPressed
          )
        else:
          cruise_active = bool(CS.out.cruiseState.enabled and not CS.out.gasPressed)
        acc_lead_visible = bool(cruise_active and dashstatus_msg and dashstatus_msg.get("Car_Follow", 0))
      msg = subarucan.create_ascent_lkas_alert(
        dat, lateral_active, CC.hudControl.visualAlert,
        armed=armed, acc_lead_visible=acc_lead_visible, legacy_2025=True,
        audible_alert=CC.hudControl.audibleAlert, chime_pulse_on=chime_pulse_on,
        unlatched_chime=unlatched_chime,
      )
    else:
      msg = subarucan.create_ascent_lkas_alert(dat, lateral_active, CC.hudControl.visualAlert)
    if msg is None or (dat[1] & 0xf) == self.ascent_lkas_alert_counter_last:
      return None
    self.ascent_lkas_alert_counter_last = dat[1] & 0xf
    return msg

  def update(self, CC, CS, now_nanos):
    _projection = self.learning_projection_observer
    if _projection is not None:
      _projection.begin(CC.actuators.torque, self.frame)
    actuators = CC.actuators
    hud_control = CC.hudControl
    pcm_cancel_cmd = CC.cruiseControl.cancel

    can_sends = []
    if self.stop_start is not None:
      request = self.stop_start.update(CC, CS, now_nanos / 1e9, now_nanos=now_nanos)
      if request is not None:
        can_sends.append(request)

    if self.avh_startup is not None:
      now = now_nanos / 1e9
      source = CS.avh_sources
      safe = (CS.out.canValid and not CS.out.canTimeout and not source.blocked and source.fresh(now) and
              CS.out.standstill and not CS.out.gasPressed and not CS.out.steerFaultPermanent and
              not CS.out.steerFaultTemporary and not CS.out.accFaulted and
              CS.out.gearShifter == structs.CarState.GearShifter.park)
      can_sends.extend(self.avh_startup.update(now, source.frames, self.avh_startup.configured(now), safe,
                                             CC.enabled or CC.latActive or CC.longActive))

    # *** steering ***
    lka_supported = self.CP.carFingerprint in SUBARU_LKA_CARS
    is_lka_mode = lka_supported and bool(getattr(CS, "lka_armed", False))
    is_lka_nudge = is_lka_mode and bool(CC.latActive)
    angle_target = actuators.steeringAngleDeg
    if not is_lka_mode:
      self.lka_idle_torque = 0.0
      self.lka_entry_torque = 0.0
      self.lka_was_nudge = False
    elif not is_lka_nudge:
      self.lka_idle_torque = 0.92 * self.lka_idle_torque + 0.08 * float(CS.out.steeringTorque)
      self.lka_entry_torque = 0.0
      self.lka_was_nudge = False
    elif not self.lka_was_nudge:
      if hud_control.leftLaneDepart:
        nudge_sign = -1.0
      elif hud_control.rightLaneDepart:
        nudge_sign = 1.0
      else:
        angle_delta = float(angle_target - CS.out.steeringAngleDeg)
        nudge_sign = -1.0 if angle_delta < -0.1 else (1.0 if angle_delta > 0.1 else 0.0)
      if nudge_sign < 0.0:
        self.lka_entry_torque = float(np.clip(self.lka_idle_torque, -_LKA_CURVE_BASE_TORQUE_MAX, 0.0))
      elif nudge_sign > 0.0:
        self.lka_entry_torque = float(np.clip(self.lka_idle_torque, 0.0, _LKA_CURVE_BASE_TORQUE_MAX))
      else:
        self.lka_entry_torque = 0.0
      self.lka_was_nudge = True
    if self.angle_filter is not None:
      if is_lka_mode:
        if CC.latActive:
          self.angle_filter.update_alpha(0.03)
          angle_target = self.angle_filter.update(angle_target)
        else:
          self.angle_filter.x = CS.out.steeringAngleDeg
          angle_target = CS.out.steeringAngleDeg
      else:
        angle_target = jacobw_filter_angle(self.angle_filter, angle_target, CS.out.vEgo, CC.latActive)
    if (self.frame % self.p.STEER_STEP) == 0:
      if self.CP.carFingerprint in GEN2_ANGLE_PORTS:
        independent_lateral = subaru_aol_qualified(self.CP, marked_only=True)
        if self.CP.carFingerprint == CAR.SUBARU_LEGACY_2025:
          if CC.latActive and not CC.enabled:
            # Hold max AOL angle cleanly inside the 210 deg cutout ceiling instead of steering out of bounds.
            angle_target = float(np.clip(angle_target, -200., 200.))
          max_mads_angle = 210. if self.angle_was_active else 200.
          aol_motion_ok = CC.enabled or (CS.out.vEgoRaw > 0.44704 and abs(CS.out.steeringAngleDeg) <= max_mads_angle)
        else:
          # Preserve large-turn admission; active Jacobw ports retain their native angle envelope.
          angle_continuation = (self.angle_was_active and self.angle_filter is not None and
                                abs(CS.out.steeringAngleDeg) < JACOBW_MAX_ANGLE)
          aol_motion_ok = CC.enabled or (CS.out.vEgoRaw > 0.44704 and
                                         (abs(CS.out.steeringAngleDeg) < 120. or angle_continuation))
        gear_ok = (
          CS.out.gearShifter in (structs.CarState.GearShifter.drive, structs.CarState.GearShifter.manumatic)
          if self.CP.carFingerprint in FROGGER_ANGLE_SIBLINGS | {CAR.SUBARU_LEGACY_2025}
          else CS.out.gearShifter == structs.CarState.GearShifter.drive
        )
        lateral_off = (
          self._subaru_effective_lateral_off(CS, CC)
          if self.CP.carFingerprint in FROGGER_ANGLE_SIBLINGS | SUBARU_LKA_CARS
          else False
        )
        angle_available = (CC.latActive and aol_motion_ok and CS.out.cruiseState.available and
                           not bool(getattr(CS, "cruise_soft_disable", False)) and
                           (independent_lateral or is_lka_nudge or (CC.enabled and CS.out.cruiseState.enabled and not CS.out.brakePressed)) and
                           gear_ok and
                           not lateral_off and
                           not CS.out.standstill and not CS.out.steerFaultTemporary and not CS.out.steerFaultPermanent)
        is_lka_bsd = is_lka_nudge and (
          (hud_control.leftLaneDepart and CS.out.leftBlindspot) or
          (hud_control.rightLaneDepart and CS.out.rightBlindspot)
        )
        coop_active = self.coop_enabled and not is_lka_mode
        angle_active = self.angle_active(CS, angle_available, lka_nudge=is_lka_nudge, apply_angle=angle_target,
                                         coop_active=coop_active, lka_bsd=is_lka_bsd)
        if self.CP.carFingerprint in FROGGER_ANGLE_SIBLINGS | {CAR.SUBARU_LEGACY_2025}:
          if (self.CP.carFingerprint == CAR.SUBARU_LEGACY_2025 and not CC.enabled and
              coop_active and angle_active and abs(CS.out.steeringAngleDeg) >= 200.0 and
              (CS.out.steeringTorque * CS.out.steeringAngleDeg > 0.0 or
               CS.out.steeringRateDeg * CS.out.steeringAngleDeg > 0.0)):
            self.angle_handoff_active = True
            angle_active = False
            self.eps_stall_count = 0
            self.coop_lag_frames = 0
          angle_err = self.apply_angle_last - CS.out.steeringAngleDeg
          abs_angle_err = abs(angle_err)
          driver_outrunning = (
            coop_active and abs_angle_err > 4.0 and (
              (abs(CS.out.steeringTorque) > COOP_TORQUE_DEADZONE and CS.out.steeringTorque * angle_err < 0.0) or
              (abs(CS.out.steeringRateDeg) > 35.0 and CS.out.steeringRateDeg * angle_err < 0.0)
            )
          )
          driver_fast_turn = (
            coop_active and
            abs(CS.out.steeringRateDeg) > 90.0 and
            abs(CS.out.steeringTorque) > 130.0 and
            CS.out.steeringTorque * CS.out.steeringRateDeg > 0.0
          )
          if angle_active and self.angle_was_active and (driver_outrunning or driver_fast_turn):
            self.coop_lag_frames += 1
            if self.coop_lag_frames >= 3:
              self.angle_handoff_active = True
              angle_active = False
              self.eps_stall_count = 0
              self.coop_lag_frames = 0
          else:
            self.coop_lag_frames = 0
          if angle_active and self.angle_was_active and abs_angle_err > 5.0:
            self.eps_stall_count += 1
            if abs_angle_err > 7.0 or self.eps_stall_count >= 4:
              # Yield via handoff before EPS rack latches Steer_Error_1, then re-sync next step.
              self.angle_handoff_active = True
              angle_active = False
              self.eps_stall_count = 0
              self.coop_lag_frames = 0
          else:
            self.eps_stall_count = 0
          if not angle_active and self.angle_filter is not None:
            self.angle_filter.x = CS.out.steeringAngleDeg
        coop_max_angle = (210.0 if (self.CP.carFingerprint == CAR.SUBARU_LEGACY_2025 and not CC.enabled)
                          else (JACOBW_MAX_ANGLE if self.CP.carFingerprint in FROGGER_ANGLE_SIBLINGS else 545.0))
        angle_target = self.coop_steer.update(angle_target, self.apply_angle_last, CS.out.steeringAngleDeg,
                                              CS.out.steeringTorque, angle_active,
                                              enabled=coop_active, max_angle=coop_max_angle, v_ego=CS.out.vEgo,
                                              steer_rate=CS.out.steeringRateDeg)
        if self.CP.carFingerprint == CAR.SUBARU_ASCENT_2023 and not self.ascent_angle_initialized:
          self.apply_angle_last = CS.out.steeringAngleDeg
          self.ascent_angle_initialized = True
          angle_active = False
        if is_lka_nudge:
          lka_limits = _LKA_BSD_ANGLE_LIMITS if is_lka_bsd else _LKA_ANGLE_LIMITS
          raw_angle = apply_std_steer_angle_limits(angle_target, self.apply_angle_last,
                                                   CS.out.vEgoRaw, CS.out.steeringAngleDeg, angle_active,
                                                   lka_limits)
          if angle_active:
            self.lka_rate_ramp = min(1.0, self.lka_rate_ramp + (0.08 if is_lka_bsd else 0.05))
            apply_angle = self.apply_angle_last + self.lka_rate_ramp * (raw_angle - self.apply_angle_last)
          else:
            self.lka_rate_ramp = 0.0
            apply_angle = raw_angle
        elif self.CP.carFingerprint == CAR.SUBARU_LEGACY_2025:
          self.lka_rate_ramp = 0.0
          apply_angle = apply_std_steer_angle_limits(angle_target, self.apply_angle_last,
                                                     CS.out.vEgoRaw, CS.out.steeringAngleDeg, angle_active,
                                                     self.p.LEGACY_2025_ANGLE_LIMITS)
        elif self.CP.carFingerprint in (CAR.SUBARU_ASCENT_2023, CAR.SUBARU_OUTBACK_2023):
          self.lka_rate_ramp = 0.0
          apply_angle = apply_std_steer_angle_limits(actuators.steeringAngleDeg, self.apply_angle_last,
                                                     CS.out.vEgoRaw, CS.out.steeringAngleDeg, angle_active,
                                                     self.p.FIXED_ANGLE_LIMITS)
        elif self.CP.carFingerprint in (CAR.SUBARU_CROSSTREK_2025, CAR.SUBARU_IMPREZA_2025):
          self.lka_rate_ramp = 0.0
          assert self.VM is not None
          apply_angle, angle_active = jacobw_limit_angle(
            angle_target, self.apply_angle_last, CS.out.vEgo,
            CS.out.steeringAngleDeg, angle_active, self.p, self.VM)
        else:
          self.lka_rate_ramp = 0.0
          assert self.VM is not None
          apply_angle = apply_steer_angle_limits_vm(actuators.steeringAngleDeg, self.apply_angle_last,
                                                    CS.out.vEgoRaw, CS.out.steeringAngleDeg, angle_active,
                                                    self.p, self.VM)
        self.apply_angle_last = apply_angle
        self.angle_was_active = angle_active
        if not angle_active:
          self.coop_steer.reset()
        angle_bus = CanBus.main
        set_3 = 2 if is_lka_mode else 3
        can_sends.append(subarucan.create_steering_control_angle(self.packer, apply_angle, angle_active, angle_bus, set_3=set_3))
      else:
        apply_torque = int(round(actuators.torque * self.p.STEER_MAX))

        # limits due to driver torque

        new_torque = int(round(apply_torque))
        if _projection is not None:
          _projection.input(new_torque, self.p.STEER_MAX, self.apply_torque_last, CS.out.steeringTorque, self.p, limiter='driver')
        apply_torque = apply_driver_steer_torque_limits(new_torque, self.apply_torque_last, CS.out.steeringTorque, self.p)

        torque_active = CC.latActive and not getattr(CS, "high_angle_cut", False)
        if not torque_active:
          apply_torque = 0

        if self.CP.flags & SubaruFlags.PREGLOBAL:
          can_sends.append(subarucan.create_preglobal_steering_control(self.packer, self.frame // self.p.STEER_STEP, apply_torque, CC.latActive))
          if _projection is not None:
            _projection.emit('subaru.PREGLOBAL_ES_LKAS', apply_torque, CC.latActive, can_sends[-1])
        else:
          apply_steer_req = torque_active

          if self.CP.flags & SubaruFlags.STEER_RATE_LIMITED:
            # Steering rate fault prevention
            self.steer_rate_counter, apply_steer_req = \
              common_fault_avoidance(abs(CS.out.steeringRateDeg) > MAX_STEER_RATE, apply_steer_req,
                                     self.steer_rate_counter, MAX_STEER_RATE_FRAMES)

          can_sends.append(subarucan.create_steering_control(self.packer, apply_torque, apply_steer_req))
          if _projection is not None:
            _projection.emit('subaru.ES_LKAS', apply_torque, apply_steer_req, can_sends[-1])

        self.apply_torque_last = apply_torque

    # *** longitudinal ***

    requested_accel = actuators.accel
    if self.crosstrek_alpha:
      if not CC.longActive:
        self.crosstrek_alpha_accel = 0.0
      elif self.frame % 5 == 0:
        # Bound the rise of each 20 Hz command. Braking and withdrawal take effect in the next frame.
        self.crosstrek_alpha_accel = min(requested_accel, max(0.0, self.crosstrek_alpha_accel) + CROSSTREK_ALPHA_ACCEL_RISE_PER_COMMAND)
      requested_accel = self.crosstrek_alpha_accel

    if CC.longActive:
      apply_throttle = int(round(np.interp(requested_accel, CarControllerParams.THROTTLE_LOOKUP_BP, CarControllerParams.THROTTLE_LOOKUP_V)))
      apply_rpm = int(round(np.interp(requested_accel, CarControllerParams.RPM_LOOKUP_BP, CarControllerParams.RPM_LOOKUP_V)))
      apply_brake = int(round(np.interp(requested_accel, CarControllerParams.BRAKE_LOOKUP_BP, CarControllerParams.BRAKE_LOOKUP_V)))

      # limit min and max values
      cruise_throttle = np.clip(apply_throttle, CarControllerParams.THROTTLE_MIN, CarControllerParams.THROTTLE_MAX)
      cruise_rpm = np.clip(apply_rpm, CarControllerParams.RPM_MIN, CarControllerParams.RPM_MAX)
      cruise_brake = np.clip(apply_brake, CarControllerParams.BRAKE_MIN, CarControllerParams.BRAKE_MAX)
      # Pair service braking with EyeSight's engine-braking request at the brake-light threshold.
      if (self.crosstrek_alpha and cruise_brake >= CROSSTREK_ALPHA_ENGINE_BRAKE_PRESSURE and
          not (CS.out.standstill or CS.out.gasPressed or CS.out.brakePressed)):
        cruise_throttle = CarControllerParams.THROTTLE_ENGINE_BRAKE
    else:
      cruise_throttle = CarControllerParams.THROTTLE_INACTIVE
      cruise_rpm = CarControllerParams.RPM_MIN
      cruise_brake = CarControllerParams.BRAKE_MIN

    from opendbc.car.subaru.software_cruise_sender import send as send_software_cruise
    can_sends.extend(send_software_cruise(self, CC, CS, now_nanos))
    from opendbc.car.subaru.sng_sender import send as send_sng
    can_sends.extend(send_sng(self, CC, CS, now_nanos))

    # *** alerts and pcm cancel ***
    chime_pulse_on = self._update_lka_chime_pulse(hud_control)
    frogger_hud = self.CP.carFingerprint in FROGGER_ANGLE_SIBLINGS | {CAR.SUBARU_LEGACY_2025}
    aol_unlatched_warn, unlatched_chime = self._update_aol_unlatched_ux(
      CC, CS, frogger_hud=frogger_hud, lka_supported=lka_supported,
    )
    enabled_for_dash_2025 = (
      self._subaru_aol_dash_green(
        hud_control,
        CS,
        bool(CS.out.cruiseState.available),
        bool(lka_supported and getattr(CS, "lka_armed", False)),
        self._subaru_effective_lateral_off(CS, CC),
      )
      if frogger_hud else self.angle_was_active
    )
    if aol_unlatched_warn:
      enabled_for_dash_2025 = False
    lkas_alert_msg = self._ascent_lkas_alert(CC, CS, chime_pulse_on=chime_pulse_on, unlatched_chime=unlatched_chime)
    if lkas_alert_msg is not None:
      if unlatched_chime:
        self.aol_unlatched_chime_frames = max(0, self.aol_unlatched_chime_frames - 1)
      can_sends.append(lkas_alert_msg)
    if self.CP.flags & SubaruFlags.PREGLOBAL:
      if self.CP.carFingerprint != CAR.SUBARU_OUTBACK_PREGLOBAL and self.frame % 5 == 0:
        # 1 = main, 2 = set shallow, 3 = set deep, 4 = resume shallow, 5 = resume deep
        # disengage ACC when OP is disengaged
        if pcm_cancel_cmd:
          cruise_button = 1
        # turn main on if off and past start-up state
        elif not CS.out.cruiseState.available and CS.ready:
          cruise_button = 1
        else:
          cruise_button = CS.cruise_button

        # unstick previous mocked button press
        if cruise_button == 1 and self.cruise_button_prev == 1:
          cruise_button = 0
        self.cruise_button_prev = cruise_button

        can_sends.append(subarucan.create_preglobal_es_distance(self.packer, cruise_button, CS.es_distance_msg))

    else:
      if self.frame % 10 == 0:
        can_sends.append(subarucan.create_es_dashstatus(self.packer, self.frame // 10, CS.es_dashstatus_msg, CC.enabled,
                                                        self.CP.openpilotLongitudinalControl, CC.longActive, hud_control.leadVisible,
                                                        lkas_off_msg=aol_unlatched_warn))

        if frogger_hud:
          in_drive = CS.out.gearShifter in (structs.CarState.GearShifter.drive, structs.CarState.GearShifter.manumatic)
          cruise_available = CS.out.cruiseState.available and not bool(getattr(CS, "cruise_soft_disable", False))
          if lka_supported:
            lka_mode = bool(getattr(CS, "lka_armed", False))
            lateral_off = self._subaru_effective_lateral_off(CS, CC)
            any_lateral_toggle_on = bool(getattr(CS, "aol_enabled", True)) or bool(getattr(CS, "lka_enabled", False))
            wheel_ready = bool(cruise_available and any_lateral_toggle_on)
            if not (in_drive and cruise_available) or lateral_off:
              self.left_depart_latched = False
              self.right_depart_latched = False
              left_line = 0
              right_line = 0
              left_depart = False
              right_depart = False
            else:
              steer_gate = abs(CS.out.steeringAngleDeg) >= 20.0 if lka_mode else False
              bsd_blinker_override = (
                (CS.out.leftBlinker and CS.out.leftBlindspot and bool(hud_control.leftLaneDepart)) or
                (CS.out.rightBlinker and CS.out.rightBlindspot and bool(hud_control.rightLaneDepart))
              )
              blinker_gate = lka_mode and (CS.out.leftBlinker or CS.out.rightBlinker) and not bsd_blinker_override
              if blinker_gate:
                self.left_depart_latched = False
                self.right_depart_latched = False
                left_depart = False
                right_depart = False
                left_line = 0
                right_line = 0
              else:
                raw_left_depart = bool(hud_control.leftLaneDepart)
                raw_right_depart = bool(hud_control.rightLaneDepart)
                left_depart = (raw_left_depart or self.left_depart_latched) and (not CS.out.leftBlinker or bool(CS.out.leftBlindspot))
                right_depart = (raw_right_depart or self.right_depart_latched) and (not CS.out.rightBlinker or bool(CS.out.rightBlindspot))
                self.left_depart_latched = raw_left_depart
                self.right_depart_latched = raw_right_depart

                left_line = 3 if left_depart else (0 if steer_gate else (1 if hud_control.leftLaneVisible else 0))
                right_line = 3 if right_depart else (0 if steer_gate else (1 if hud_control.rightLaneVisible else 0))
          else:
            lateral_off = self._subaru_effective_lateral_off(CS, CC)
            aol_enabled = bool(getattr(CS, "aol_enabled", True))
            if self.CP.carFingerprint in FROGGER_ANGLE_SIBLINGS:
              aol_enabled = aol_enabled and subaru_aol_qualified(self.CP, marked_only=True)
            wheel_ready = bool(cruise_available and aol_enabled)
            lanes_visible = hud_control.lanesVisible or (
              self.CP.carFingerprint in FROGGER_ANGLE_SIBLINGS and self.angle_was_active)
            if not (in_drive and cruise_available) or lateral_off or not lanes_visible:
              left_line = 0
              right_line = 0
              left_depart = False
              right_depart = False
            else:
              left_line = 1 if hud_control.leftLaneVisible else 0
              right_line = 1 if hud_control.rightLaneVisible else 0
              left_depart = bool(hud_control.leftLaneDepart)
              right_depart = bool(hud_control.rightLaneDepart)

          if aol_unlatched_warn:
            wheel_ready = False
            left_line = 0
            right_line = 0
            left_depart = False
            right_depart = False
            self.left_depart_latched = False
            self.right_depart_latched = False

          can_sends.append(subarucan.create_es_lkas_state(
            self.packer, self.frame // 10, CS.es_lkas_state_msg, enabled_for_dash_2025, hud_control.visualAlert,
            left_line, right_line, left_depart, right_depart,
            ready=wheel_ready, lkas_active=True, in_drive=in_drive,
            steering_active=self.angle_was_active and CC.latActive,
            audible_alert=hud_control.audibleAlert, chime_pulse_on=chime_pulse_on,
          ))
        else:
          lkas_active = self.angle_was_active if self.CP.carFingerprint in GEN2_ANGLE_PORTS else CC.enabled
          lkas_state_msg = CS.es_lkas_state_msg
          if self.CP.carFingerprint in GEN2_ANGLE_PORTS or subaru_aol_qualified(self.CP, marked_only=True):
            if self.CP.carFingerprint not in GEN2_ANGLE_PORTS:
              lkas_active = CC.latActive
            lkas_state_msg = dict(lkas_state_msg, LKAS_ACTIVE=int(lkas_active))
          can_sends.append(subarucan.create_es_lkas_state(self.packer, self.frame // 10, lkas_state_msg, lkas_active, hud_control.visualAlert,
                                                          hud_control.leftLaneVisible, hud_control.rightLaneVisible,
                                                          hud_control.leftLaneDepart, hud_control.rightLaneDepart))

        if self.CP.flags & SubaruFlags.SEND_INFOTAINMENT:
          if frogger_hud:
            can_sends.append(subarucan.create_es_infotainment(
              self.packer, self.frame // 10, CS.es_infotainment_msg, hud_control.visualAlert,
              audible_alert=hud_control.audibleAlert, legacy_2025=True,
            ))
          else:
            can_sends.append(subarucan.create_es_infotainment(
              self.packer, self.frame // 10, CS.es_infotainment_msg, hud_control.visualAlert,
            ))

      if self.CP.openpilotLongitudinalControl:
        if self.frame % 5 == 0:
          can_sends.append(subarucan.create_es_status(self.packer, self.frame // 5, CS.es_status_msg,
                                                      self.CP.openpilotLongitudinalControl, CC.longActive, cruise_rpm))

          can_sends.append(subarucan.create_es_brake(self.packer, self.frame // 5, CS.es_brake_msg,
                                                     self.CP.openpilotLongitudinalControl, CC.longActive, cruise_brake))

          can_sends.append(subarucan.create_es_distance(self.packer, self.frame // 5, CS.es_distance_msg, 0, pcm_cancel_cmd,
                                                        self.CP.openpilotLongitudinalControl, cruise_brake > 0, cruise_throttle))
      else:
        cancel_frame_ready = True
        if self.CP.carFingerprint in FROGGER_ANGLE_SIBLINGS | {CAR.SUBARU_ASCENT_2023, CAR.SUBARU_LEGACY_2025}:
          stock_counter = CS.es_distance_msg["COUNTER"]
          cancel_frame_ready = stock_counter != self.ascent_es_distance_counter_last
          self.ascent_es_distance_counter_last = stock_counter
        if pcm_cancel_cmd and cancel_frame_ready:
          if not (self.CP.flags & SubaruFlags.HYBRID):
            bus = CanBus.alt if self.CP.flags & SubaruFlags.GLOBAL_GEN2 else CanBus.main
            can_sends.append(subarucan.create_es_distance(self.packer, CS.es_distance_msg["COUNTER"] + 1, CS.es_distance_msg, bus, pcm_cancel_cmd))

      if self.CP.flags & SubaruFlags.DISABLE_EYESIGHT:
        # Tester present (keeps eyesight disabled)
        if self.frame % 100 == 0:
          can_sends.append(make_tester_present_msg(GLOBAL_ES_ADDR, CanBus.camera, suppress_response=True))

        # Create all of the other eyesight messages to keep the rest of the car happy when eyesight is disabled
        if self.frame % 5 == 0:
          can_sends.append(subarucan.create_es_highbeamassist(self.packer))

        if self.frame % 10 == 0:
          can_sends.append(subarucan.create_es_static_1(self.packer))

        if self.frame % 2 == 0:
          can_sends.append(subarucan.create_es_static_2(self.packer))

    new_actuators = actuators.as_builder()
    if self.crosstrek_alpha:
      new_actuators.accel = requested_accel
    new_actuators.torque = self.apply_torque_last / self.p.STEER_MAX
    new_actuators.torqueOutputCan = self.apply_torque_last
    if self.CP.carFingerprint in GEN2_ANGLE_PORTS:
      new_actuators.steeringAngleDeg = self.apply_angle_last

    self.frame += 1
    if _projection is not None:
      _projection.finish(new_actuators.torque)
    return new_actuators, can_sends
