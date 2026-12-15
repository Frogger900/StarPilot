import unittest

from opendbc.can import CANParser
from opendbc.car import Bus, structs
from opendbc.car.subaru.carcontroller import CarController
from opendbc.car.subaru.coop_steering import (
  COOP_LAG_TAPER_END_TORQUE,
  COOP_LAG_TAPER_START_TORQUE,
  COOP_MODEL_ASSIST_MAX_LEAD_DEG,
  COOP_MODEL_ASSIST_MAX_RATE_V,
  COOP_OVERRIDE_TORQUE_HIGH_LEGACY,
  COOP_OVERRIDE_TORQUE_HIGH_SIBLING,
  COOP_OVERRIDE_TORQUE_LOW_LEGACY,
  COOP_OVERRIDE_TORQUE_LOW_SIBLING,
  COOP_RESISTANCE_LAG_DEG,
  COOP_RESUME_MAX_RATE_V,
  COOP_RESUME_RAMP_ACCEL_DEG_S2,
  COOP_TORQUE_DEADZONE,
  COOP_TORQUE_FULL_BLEND,
  COOP_UNWIND_LEAD_DEG,
  SubaruCoopSteeringController,
  eligible,
  prepare,
  selected,
)
from opendbc.car.subaru.interface import CarInterface
from opendbc.car.subaru.stock_aol import qualified as stock_aol_qualified
from opendbc.car.subaru.tests.test_ascent_angle import setup_controller, step
from opendbc.car.subaru.values import CAR, DBC, FROGGER_ANGLE_SIBLINGS, SubaruFlags
from opendbc.safety.tests import test_subaru_gen2_angle_pair as pair
from opendbc.safety.tests.libsafety import libsafety_py


COOP_CARS = FROGGER_ANGLE_SIBLINGS | {CAR.SUBARU_LEGACY_2025}


def _setup_coop_controller(car, *, coop_enabled=True, aol_marked=True):
  cp, _, command, state = setup_controller(car)
  if aol_marked:
    cp.alternativeExperience = 32
  prepare(cp, coop_enabled)
  controller = CarController(DBC[car], cp)
  return cp, controller, command, state


class TestSubaruCoopEligibilityAndStartup(unittest.TestCase):
  def test_only_frogger_siblings_and_legacy_2025_are_eligible_and_keep_stock_aol_qualified(self):
    for car in CAR:
      cp = CarInterface.get_params(car, {0: {}, 1: {}, 2: {}}, [], False, False, False)
      expected_eligible = car in COOP_CARS
      self.assertEqual(eligible(cp), expected_eligible, car)

      before = cp.to_dict()
      before_param = cp.safetyConfigs[0].safetyParam
      prepare(cp, True)
      self.assertEqual(selected(cp), expected_eligible, car)
      if expected_eligible:
        self.assertTrue(bool(cp.flags & SubaruFlags.COOP_STEERING))
        self.assertEqual(cp.safetyConfigs[0].safetyParam, before_param)
        self.assertTrue(stock_aol_qualified(cp, marked_only=False))
        cp.alternativeExperience = 32
        self.assertTrue(stock_aol_qualified(cp, marked_only=True))
      else:
        self.assertEqual(cp.to_dict(), before, car)

      prepare(cp, False)
      self.assertFalse(selected(cp), car)
      if expected_eligible:
        self.assertFalse(bool(cp.flags & SubaruFlags.COOP_STEERING))


class TestSubaruCoopSteeringLaw(unittest.TestCase):
  def test_resting_hand_deadzone_passes_model_angle_unchanged(self):
    ctrl = SubaruCoopSteeringController()
    self.assertEqual(ctrl.update(12.3, 12.3, 12.3, 0.0, True, enabled=True, max_angle=200.0), 12.3)
    for trq in (-55.0, -30.0, 0.0, 48.0, 55.0):
      out = ctrl.update(12.3, 12.0, 12.1, trq, True, enabled=True, max_angle=200.0)
      self.assertEqual(out, 12.3)
      self.assertFalse(ctrl.coop_active)
      self.assertFalse(ctrl.blending_back)

  def test_active_tracking_trailing_lag_and_direction_guard_in_both_signs(self):
    for sign in (-1.0, 1.0):
      ctrl = SubaruCoopSteeringController()
      # Prime was_active cleanly hands-off at 0 deg.
      self.assertEqual(ctrl.update(0.0, 0.0, 0.0, 0.0, True, enabled=True, max_angle=200.0), 0.0)
      # Partial blend at 100 CAN (< COOP_TORQUE_FULL_BLEND=120) moves less than full blend at 120 CAN.
      partial_out = ctrl.update(0.0, 0.0, 6.0 * sign, 100.0 * sign, True, enabled=True, max_angle=200.0)
      self.assertGreater(abs(partial_out), 0.0)
      self.assertLess(abs(partial_out), (6.0 - COOP_RESISTANCE_LAG_DEG) * 0.99)

      # Push driver wheel to 6.0*sign with full-blend torque (120 CAN == COOP_TORQUE_FULL_BLEND):
      # target should trail meas by COOP_RESISTANCE_LAG_DEG (0.40 deg).
      ctrl = SubaruCoopSteeringController()
      self.assertEqual(ctrl.update(0.0, 0.0, 0.0, 0.0, True, enabled=True, max_angle=200.0), 0.0)
      out = ctrl.update(0.0, 0.0, 6.0 * sign, 120.0 * sign, True, enabled=True, max_angle=200.0)
      self.assertAlmostEqual(out, (6.0 - COOP_RESISTANCE_LAG_DEG) * sign, places=4)
      self.assertTrue(ctrl.coop_active)

      # Direction guard: if model steers further in driver's push direction, allow smooth
      # cooperative assist toward further_model without jumping > COOP_MODEL_ASSIST_MAX_LEAD_DEG
      # ahead of meas on a single tick, converging smoothly onto further_model as the wheel turns.
      further_model = 10.0 * sign
      out_further = ctrl.update(further_model, out, 6.5 * sign, 120.0 * sign, True, enabled=True, max_angle=200.0)
      self.assertGreater(abs(out_further), abs(out))
      self.assertLessEqual(abs(out_further), 6.5 + COOP_MODEL_ASSIST_MAX_LEAD_DEG + 1e-6)
      cur_out = out_further
      for step_i in range(40):
        cur_meas = min(10.0, 6.5 + (step_i + 1) * 0.20) * sign
        cur_out = ctrl.update(further_model, cur_out, cur_meas, 120.0 * sign, True, enabled=True, max_angle=200.0)
        self.assertLessEqual(sign * (cur_out - cur_meas), COOP_MODEL_ASSIST_MAX_LEAD_DEG + 1e-6)
      self.assertAlmostEqual(cur_out, further_model, places=4)

  def test_high_torque_lag_taper_relieves_eps_without_leading_wheel_or_snap_back(self):
    ctrl = SubaruCoopSteeringController()
    self.assertEqual(ctrl.update(0.0, 0.0, 0.0, 0.0, True, enabled=True, max_angle=200.0), 0.0)
    mid_trq = 0.5 * (COOP_LAG_TAPER_START_TORQUE + COOP_LAG_TAPER_END_TORQUE)
    out_mid = ctrl.update(0.0, 0.0, 10.0, mid_trq, True, enabled=True, max_angle=200.0)
    self.assertAlmostEqual(out_mid, 10.0 - 0.5 * COOP_RESISTANCE_LAG_DEG, places=4)

    # At and above COOP_LAG_TAPER_END_TORQUE, lag reaches exact 0.0 and never leads meas_angle.
    out_end = ctrl.update(0.0, out_mid, 10.0, COOP_LAG_TAPER_END_TORQUE, True, enabled=True, max_angle=200.0)
    self.assertAlmostEqual(out_end, 10.0, places=4)
    out_high = ctrl.update(0.0, out_end, 10.0, 300.0, True, enabled=True, max_angle=200.0)
    self.assertAlmostEqual(out_high, 10.0, places=4)

    # Relaxing torque back to 160 holds position monotonically without snapping back toward model_angle.
    held = ctrl.update(0.0, out_high, 10.0, 160.0, True, enabled=True, max_angle=200.0)
    self.assertAlmostEqual(held, out_high, places=6)

  def test_anti_snap_back_when_easing_grip_above_deadzone(self):
    ctrl = SubaruCoopSteeringController()
    self.assertEqual(ctrl.update(0.0, 0.0, 0.0, 0.0, True, enabled=True, max_angle=200.0), 0.0)
    # Ramp wheel & target out to +8.0 deg with 120 CAN (0.40 deg lag -> meas=8.4).
    apply_last = 0.0
    meas = 8.4
    apply_last = ctrl.update(0.0, apply_last, meas, 120.0, True, enabled=True, max_angle=200.0)
    self.assertAlmostEqual(apply_last, 8.0, places=4)

    # Driver relaxes torque from 120 -> 90 -> 56 CAN while still holding wheel at +8.2 deg.
    # Because follow_angle (7.8) < apply_last (8.0), target MUST hold at 8.0 with zero snap-back.
    for trq in (120.0, 90.0, 56.0):
      held = ctrl.update(0.0, apply_last, 8.2, trq, True, enabled=True, max_angle=200.0)
      self.assertAlmostEqual(held, apply_last, places=6)
      self.assertTrue(ctrl.coop_active)

  def test_caster_guided_unwind_tracks_wheel_back_without_apex_freeze_in_both_signs(self):
    for sign in (-1.0, 1.0):
      for trq in (60.0, 160.0):
        ctrl = SubaruCoopSteeringController()
        self.assertEqual(ctrl.update(120.0 * sign, 120.0 * sign, 120.0 * sign, 0.0, True, enabled=True, max_angle=200.0), 120.0 * sign)
        apply_last = 142.7 * sign
        model_angle = 120.0 * sign

        # Within COOP_UNWIND_LEAD_DEG (0.30 <= 0.45 deg), hold steady without slipping down.
        held = ctrl.update(model_angle, apply_last, (142.7 - 0.3) * sign, trq * sign, True, enabled=True, max_angle=200.0)
        self.assertAlmostEqual(held, apply_last, places=6)
        self.assertTrue(ctrl.coop_active)

        # Past COOP_UNWIND_LEAD_DEG, smoothly follow the wheel's unwind keeping |target - meas| == COOP_UNWIND_LEAD_DEG.
        for meas_abs in (141.0, 135.0, 125.0):
          apply_last = ctrl.update(model_angle, apply_last, meas_abs * sign, trq * sign, True, enabled=True, max_angle=200.0)
          self.assertAlmostEqual(apply_last, (meas_abs + COOP_UNWIND_LEAD_DEG) * sign, places=4)

        # Once meas + sign * COOP_UNWIND_LEAD_DEG reaches model_angle, clamp cleanly at model_angle.
        apply_last = ctrl.update(model_angle, apply_last, 119.5 * sign, trq * sign, True, enabled=True, max_angle=200.0)
        at_model = ctrl.update(model_angle, apply_last, 119.0 * sign, trq * sign, True, enabled=True, max_angle=200.0)
        self.assertAlmostEqual(at_model, model_angle, places=4)

        # Direction guard remains rate- and lead-bounded if model commands further in sign than follow_target.
        further_model = 150.0 * sign
        out_further = ctrl.update(further_model, 142.7 * sign, 140.0 * sign, trq * sign, True, enabled=True, max_angle=200.0)
        self.assertLessEqual(sign * (out_further - 140.0 * sign), COOP_MODEL_ASSIST_MAX_LEAD_DEG + 1e-6)
        self.assertGreaterEqual(abs(out_further), 140.0 + COOP_UNWIND_LEAD_DEG - 1e-4)

  def test_low_speed_distant_model_angle_deadzone_crossing_does_not_snap_or_oscillate(self):
    # Reproduces 00000047 seg 17 (+ -> - across -55 CAN deadzone) and seg 20 (- -> + across +55 CAN)
    # at slow speed (~3.5 mph) with distant model_angle: must never snap past rate or lead bounds.
    max_step = COOP_MODEL_ASSIST_MAX_RATE_V[0] * 0.02 + 1e-6
    for apply_init, meas_init, model_far, trqs in (
      (83.26, 82.63, 3.70, (-52.0, -64.0, -75.0, -75.0, -65.0)),
      (-42.74, -42.42, -5.21, (49.0, 61.0, 73.0, 91.0, 91.0)),
    ):
      ctrl = SubaruCoopSteeringController()
      # Prime blending_back toward distant model_far before crossing deadzone
      ctrl.update(model_far, apply_init, apply_init, 100.0 * (1.0 if apply_init > 0 else -1.0),
                  True, enabled=True, max_angle=200.0, v_ego=1.5)
      apply_last = apply_init
      for _ in range(10):
        apply_last = ctrl.update(model_far, apply_last, meas_init, trqs[0], True, enabled=True, max_angle=200.0, v_ego=1.5)
      for trq in trqs[1:]:
        out = ctrl.update(model_far, apply_last, meas_init, trq, True, enabled=True, max_angle=200.0, v_ego=1.5)
        self.assertLessEqual(abs(out - apply_last), max_step)
        sgn = 1.0 if trq > 0 else -1.0
        self.assertLessEqual(sgn * (out - meas_init), COOP_MODEL_ASSIST_MAX_LEAD_DEG + 1e-6)
        apply_last = out

    # Torque sign reversal (-75 -> +60 -> -120) must reset resume_rate_deg_s cleanly without step spikes.
    rev = SubaruCoopSteeringController()
    rev.update(0.0, 50.0, 50.0, 0.0, True, enabled=True, max_angle=200.0, v_ego=1.5)
    pos = 50.0
    for _ in range(20):
      pos = rev.update(0.0, pos, 50.0, -75.0, True, enabled=True, max_angle=200.0, v_ego=1.5)
    self.assertGreater(rev.resume_rate_deg_s, 5.0)
    out_flip = rev.update(100.0, pos, pos, 60.0, True, enabled=True, max_angle=200.0, v_ego=1.5)
    self.assertLess(rev.resume_rate_deg_s, 1.0)
    self.assertLessEqual(abs(out_flip - pos), 0.05)

  def test_smooth_release_ramp_and_mid_ramp_regrab(self):
    ctrl = SubaruCoopSteeringController()
    self.assertEqual(ctrl.update(0.0, 0.0, 0.0, 0.0, True, enabled=True, max_angle=200.0), 0.0)
    apply_last = ctrl.update(0.0, 0.0, 12.0 + COOP_RESISTANCE_LAG_DEG, 120.0, True, enabled=True, max_angle=200.0, v_ego=5.0)
    self.assertAlmostEqual(apply_last, 12.0, places=4)

    # Drop below deadzone: ramps smoothly back toward model_angle=0 with increasing step size, no jump.
    steps = []
    for _ in range(120):
      nxt = ctrl.update(0.0, apply_last, apply_last, 20.0, True, enabled=True, max_angle=200.0, v_ego=5.0)
      steps.append(abs(nxt - apply_last))
      apply_last = nxt
      if not ctrl.blending_back:
        break
    self.assertGreater(steps[0], 0.0)
    self.assertLess(steps[0], 0.02)  # 22 deg/s^2 * 0.02^2 = 0.0088 deg on first step
    self.assertFalse(ctrl.blending_back)
    self.assertLessEqual(abs(apply_last), 0.25)

    # Highway blend-back (v_ego=25.0 m/s): rate stays capped at <= 6.5 deg/s across all ticks.
    hwy_ctrl = SubaruCoopSteeringController()
    self.assertEqual(hwy_ctrl.update(0.0, 0.0, 0.0, 0.0, True, enabled=True, max_angle=200.0, v_ego=25.0), 0.0)
    hwy_last = hwy_ctrl.update(0.0, 0.0, 6.5 + COOP_RESISTANCE_LAG_DEG, 120.0, True, enabled=True, max_angle=200.0, v_ego=25.0)
    self.assertAlmostEqual(hwy_last, 6.5, places=4)
    hwy_steps = []
    for _ in range(120):
      nxt = hwy_ctrl.update(0.0, hwy_last, hwy_last, 10.0, True, enabled=True, max_angle=200.0, v_ego=25.0)
      hwy_steps.append(abs(nxt - hwy_last))
      hwy_last = nxt
      if not hwy_ctrl.blending_back:
        break
    self.assertFalse(hwy_ctrl.blending_back)
    self.assertLessEqual(max(hwy_steps), COOP_RESUME_MAX_RATE_V[2] * 0.02 + 1e-6)
    self.assertLessEqual(abs(hwy_last), 0.25)

    # Re-grab mid-ramp should immediately return to tracking cleanly.
    apply_last = ctrl.update(0.0, 0.0, 10.0 + COOP_RESISTANCE_LAG_DEG, 120.0, True, enabled=True, max_angle=200.0, v_ego=5.0)
    _ = ctrl.update(0.0, apply_last, 10.0, 0.0, True, enabled=True, max_angle=200.0, v_ego=5.0)
    self.assertTrue(ctrl.blending_back)
    regrab = ctrl.update(0.0, apply_last, 12.0, 120.0, True, enabled=True, max_angle=200.0, v_ego=5.0)
    self.assertFalse(ctrl.blending_back)
    self.assertTrue(ctrl.coop_active)
    self.assertAlmostEqual(regrab, 12.0 - COOP_RESISTANCE_LAG_DEG, places=4)

  def test_rising_active_edge_after_breakaway_ramps_smoothly(self):
    ctrl = SubaruCoopSteeringController()
    # Suppose previously overridden -> angle_active drops to False, then resumes at apply_angle_last=15.0 while model=0.0.
    self.assertEqual(ctrl.update(0.0, 15.0, 15.0, 300.0, False, enabled=True, max_angle=200.0), 0.0)
    resumed = ctrl.update(0.0, 15.0, 15.0, 10.0, True, enabled=True, max_angle=200.0)
    self.assertTrue(ctrl.blending_back)
    self.assertAlmostEqual(resumed, 15.0 - COOP_RESUME_RAMP_ACCEL_DEG_S2 * 0.02 * 0.02, places=5)

  def test_deep_turn_clamps_to_aol_envelope(self):
    ctrl = SubaruCoopSteeringController()
    self.assertEqual(ctrl.update(180.0, 180.0, 180.0, 0.0, True, enabled=True, max_angle=200.0), 180.0)
    out = ctrl.update(180.0, 195.0, 210.0, 160.0, True, enabled=True, max_angle=200.0)
    self.assertLessEqual(out, 200.0)
    out_sib = ctrl.update(180.0, 185.0, 195.0, 160.0, True, enabled=True, max_angle=190.0)
    self.assertLessEqual(out_sib, 190.0)


class TestSubaruCoopCarControllerAndPandaSafety(unittest.TestCase):
  def test_off_by_default_preserves_exact_override_and_command_behavior(self):
    for car, high, low in (
      (CAR.SUBARU_CROSSTREK_2025, 150, 100),
      (CAR.SUBARU_IMPREZA_2025, 150, 100),
      (CAR.SUBARU_LEGACY_2025, 200, 150),
    ):
      with self.subTest(car=car):
        _, controller, command, state = _setup_coop_controller(car, coop_enabled=False)
        state.out.steeringRateDeg = 0.0
        state.out.steeringAngleDeg = 10.0
        controller.apply_angle_last = 10.0
        for trq, rate, expected_req in ((high, 0, 1), (high + 1, 0, 1), (high + 1, 0, 0),
                                        (low, 0, 0), (low - 1, 2.5, 0), (0, 2.0, 0), (0, 2.0, 1)):
          state.out.steeringTorque = trq
          state.out.steeringRateDeg = rate
          _, decoded = step(controller, command, state)
          self.assertEqual(decoded['LKAS_Request'], expected_req)

  def test_coop_enabled_raises_breakaway_thresholds_and_reengage_rate(self):
    for car, high, low in (
      (CAR.SUBARU_CROSSTREK_2025, COOP_OVERRIDE_TORQUE_HIGH_SIBLING, COOP_OVERRIDE_TORQUE_LOW_SIBLING),
      (CAR.SUBARU_IMPREZA_2025, COOP_OVERRIDE_TORQUE_HIGH_SIBLING, COOP_OVERRIDE_TORQUE_LOW_SIBLING),
      (CAR.SUBARU_LEGACY_2025, COOP_OVERRIDE_TORQUE_HIGH_LEGACY, COOP_OVERRIDE_TORQUE_LOW_LEGACY),
    ):
      with self.subTest(car=car):
        _, controller, command, state = _setup_coop_controller(car, coop_enabled=True)
        state.out.steeringAngleDeg = 10.0
        controller.apply_angle_last = 10.0
        state.out.steeringRateDeg = 0.0
        # Moderate/firm steering (below raised breakaway) stays actively cooperating!
        for trq in (160.0, high - 1.0, high):
          state.out.steeringTorque = trq
          _, decoded = step(controller, command, state)
          self.assertEqual(decoded['LKAS_Request'], 1)
        # Exceeding co-op breakaway threshold cleanly disengages after 2 frames.
        state.out.steeringTorque = high + 5.0
        _, decoded1 = step(controller, command, state)
        _, decoded2 = step(controller, command, state)
        self.assertEqual(decoded1['LKAS_Request'], 1)
        self.assertEqual(decoded2['LKAS_Request'], 0)
        # Stays paused until torque < low AND rate <= 8.0 deg/s.
        state.out.steeringTorque = low
        state.out.steeringRateDeg = 4.0
        _, decoded_wait = step(controller, command, state)
        self.assertEqual(decoded_wait['LKAS_Request'], 0)
        state.out.steeringTorque = low - 1.0
        state.out.steeringRateDeg = 8.1
        _, decoded_rate_wait = step(controller, command, state)
        self.assertEqual(decoded_rate_wait['LKAS_Request'], 0)
        state.out.steeringRateDeg = 7.5
        _, decoded_clear = step(controller, command, state)
        self.assertEqual(decoded_clear['LKAS_Request'], 0)
        _, decoded_reengaged = step(controller, command, state)
        self.assertEqual(decoded_reengaged['LKAS_Request'], 1)

  def test_eps_stall_guard_still_fires_and_lka_mode_stays_isolated(self):
    # EPS stall guard fires after 4 frames of > 5 deg error (or immediately at > 7 deg) even with COOP_STEERING enabled.
    _, controller, command, state = _setup_coop_controller(CAR.SUBARU_LEGACY_2025, coop_enabled=True)
    state.out.vEgoRaw = state.out.vEgo = 5.0
    state.out.standstill = False
    state.out.steeringAngleDeg = 0.0
    command.actuators.steeringAngleDeg = 0.0
    _, decoded = step(controller, command, state)
    self.assertEqual(decoded['LKAS_Request'], 1)
    command.actuators.steeringAngleDeg = 40.0
    stalled = 0
    saw_yield = False
    for _ in range(25):
      prev_output = decoded['LKAS_Output']
      _, decoded = step(controller, command, state)
      if abs(prev_output - state.out.steeringAngleDeg) > 5.0:
        stalled += 1
      else:
        stalled = 0
      if stalled > 8 or decoded['LKAS_Request'] == 0:
        saw_yield = decoded['LKAS_Request'] == 0
        if saw_yield:
          break
    self.assertTrue(saw_yield)

    # LKA mode on Legacy 2025 retains its 175 CAN override ceiling & SET_3=2 even when COOP_STEERING=True.
    _, lka_ctrl, lka_cmd, lka_state = _setup_coop_controller(CAR.SUBARU_LEGACY_2025, coop_enabled=True)
    lka_state.lka_armed = True
    lka_cmd.enabled = False
    lka_cmd.latActive = True
    lka_cmd.hudControl.leftLaneDepart = True
    lka_cmd.actuators.steeringAngleDeg = -8.0
    lka_state.out.steeringAngleDeg = 0.0
    lka_state.out.steeringTorque = 180.0
    _, d1 = step(lka_ctrl, lka_cmd, lka_state)
    _, d2 = step(lka_ctrl, lka_cmd, lka_state)
    self.assertEqual(d1['SET_3'], 2)
    self.assertEqual(d2['LKAS_Request'], 0)
    self.assertFalse(lka_ctrl.coop_steer.coop_active)

  def test_panda_safety_accepts_full_coop_nudge_turn_release_and_breakaway_sequences(self):
    for car in sorted(COOP_CARS):
      with self.subTest(car=car):
        cp, controller, command, state = _setup_coop_controller(car, coop_enabled=True, aol_marked=True)
        packer, frames = pair.TestSubaruGen2AnglePair.sources(car, cruise=True, speed=72.0)
        safety = libsafety_py.libsafety
        safety.set_alternative_experience(0)
        safety.set_safety_hooks(cp.safetyConfigs[0].safetyModel.raw, cp.safetyConfigs[0].safetyParam)
        safety.init_tests()
        safety.set_timer(1_000_000)
        try:
          required = {0x40, 0x119, 0x11A, 0x13A, 0x13C, 0x222, 0x321}
          for f in frames:
            if f[0] in required:
              self.assertTrue(safety.safety_rx_hook(pair.TestSubaruGen2AnglePair.packet(f)))
          safety.safety_tick()
          self.assertTrue(safety.get_controls_allowed())

          command.enabled = True
          command.latActive = True
          state.out.vEgo = state.out.vEgoRaw = 20.0
          state.out.standstill = False
          angle = 0.0
          # Phase 1: baseline -> Phase 2: gentle nudge -> Phase 3: turn assist ->
          # Phase 4: caster-guided unwind -> Phase 5: release ramp ->
          # Phase 6: hard breakaway -> Phase 7: settle & re-engage
          phases = (
            [(0.0, 0.0, 0.0) for _ in range(10)] +
            [(0.0, 120.0, 0.4) for _ in range(25)] +
            [(15.0, 150.0, 0.8) for _ in range(25)] +
            [(5.0, 120.0, -0.5) for _ in range(20)] +
            [(5.0, 20.0, -0.3) for _ in range(35)] +
            [(5.0, 360.0, 1.2) for _ in range(5)] +
            [(5.0, 10.0, 0.0) for _ in range(25)]
          )
          for idx, (model_ang, trq, delta) in enumerate(phases):
            safety.set_timer(1_000_000 + idx * 20_000)
            angle = max(-180.0, min(180.0, angle + delta))
            meas_msg = packer.make_can_msg('Steering_2', 0, {'Steering_Angle': angle})
            self.assertTrue(safety.safety_rx_hook(pair.TestSubaruGen2AnglePair.packet(meas_msg)))
            state.out.steeringAngleDeg = angle
            state.out.steeringTorque = trq
            state.out.steeringRateDeg = delta / 0.02 if abs(trq) < 310.0 else 30.0
            command.actuators.steeringAngleDeg = model_ang
            steer, _ = step(controller, command, state)
            self.assertTrue(safety.safety_tx_hook(pair.TestSubaruGen2AnglePair.packet(steer)),
                            f"Panda rejected {car} steer frame during trq={trq}, angle={angle}")

          # Unwind to straight-ahead (~1 deg) before testing 70 mph (31 m/s) highway breakaway & rising-edge re-engage.
          hwy_prep = [(1.0, 0.0, -0.5) for _ in range(29)]
          hwy_speed_kph = 31.0 * 3.6
          spd_msg = packer.make_can_msg('Wheel_Speeds', 1, dict.fromkeys(('FL', 'FR', 'RL', 'RR'), hwy_speed_kph))
          hwy_seq = (
            [(1.0, 360.0, 0.1) for _ in range(4)] +
            [(1.0, 0.0, 0.15) for _ in range(15)]
          )
          saw_drop = False
          saw_reengage = False
          for j, (model_ang, trq, delta) in enumerate(hwy_prep + hwy_seq):
            t_us = 1_000_000 + (len(phases) + j) * 20_000
            safety.set_timer(t_us)
            if j == len(hwy_prep):
              self.assertTrue(safety.safety_rx_hook(pair.TestSubaruGen2AnglePair.packet(spd_msg)))
              state.out.vEgo = state.out.vEgoRaw = 31.0
            angle = max(-180.0, min(180.0, angle + delta))
            meas_msg = packer.make_can_msg('Steering_2', 0, {'Steering_Angle': angle})
            self.assertTrue(safety.safety_rx_hook(pair.TestSubaruGen2AnglePair.packet(meas_msg)))
            state.out.steeringAngleDeg = angle
            state.out.steeringTorque = trq
            state.out.steeringRateDeg = delta / 0.02
            command.actuators.steeringAngleDeg = model_ang
            steer, decoded = step(controller, command, state)
            if j >= len(hwy_prep):
              if decoded['LKAS_Request'] == 0:
                saw_drop = True
              elif saw_drop and decoded['LKAS_Request'] == 1:
                saw_reengage = True
            self.assertTrue(safety.safety_tx_hook(pair.TestSubaruGen2AnglePair.packet(steer)),
                            f"Panda rejected {car} highway rising-edge frame j={j}, req={decoded['LKAS_Request']}, angle={angle}")
          self.assertTrue(saw_drop and saw_reengage, f"{car} highway breakaway/reengage did not transition")
        finally:
          safety.set_alternative_experience(0)
          safety.set_safety_hooks(structs.CarParams.SafetyModel.noOutput, 0)
          safety.init_tests()

  def test_legacy_2025_200_deg_outward_turn_handoff_and_reengage(self):
    for sign in (-1.0, 1.0):
      with self.subTest(sign=sign):
        _, controller, command, state = _setup_coop_controller(CAR.SUBARU_LEGACY_2025, coop_enabled=True)
        command.enabled = False
        command.latActive = True
        state.out.vEgo = state.out.vEgoRaw = 10.0
        state.out.standstill = False

        # Engage below 200 deg and wind outward toward 200.5 deg under sub-breakaway torque (240 < 265).
        state.out.steeringAngleDeg = 199.5 * sign
        state.out.steeringTorque = 240.0 * sign
        state.out.steeringRateDeg = 5.0 * sign
        controller.apply_angle_last = 199.5 * sign
        _, active_d = step(controller, command, state)
        self.assertEqual(active_d['LKAS_Request'], 1)
        # While still < 200 deg, coop_max_angle=210 allows tracking past 200 without wall clamping.
        state.out.steeringAngleDeg = 199.9 * sign
        controller.apply_angle_last = 199.8 * sign
        command.actuators.steeringAngleDeg = 200.5 * sign
        _, d_pass = step(controller, command, state)
        self.assertEqual(d_pass['LKAS_Request'], 1)

        # Crossing >= 200 deg while steering outward yields immediately (no 200 deg wall fault!).
        state.out.steeringAngleDeg = 200.5 * sign
        state.out.steeringTorque = 240.0 * sign
        state.out.steeringRateDeg = 40.0 * sign
        _, handoff_d = step(controller, command, state)
        self.assertEqual(handoff_d['LKAS_Request'], 0)
        self.assertTrue(controller.angle_handoff_active)

        # Remains handed off above 200 deg with no ping-pong, even if rate slows.
        state.out.steeringAngleDeg = 205.0 * sign
        state.out.steeringTorque = 10.0 * sign
        state.out.steeringRateDeg = 2.0 * sign
        _, hold_d = step(controller, command, state)
        self.assertEqual(hold_d['LKAS_Request'], 0)

        # Unwinding back below 200 deg while still turning fast stays handed off until rate settles.
        state.out.steeringAngleDeg = 199.5 * sign
        state.out.steeringRateDeg = -25.0 * sign
        _, resume_wait = step(controller, command, state)
        self.assertEqual(resume_wait['LKAS_Request'], 0)
        state.out.steeringRateDeg = -2.0 * sign
        _, resume_settling = step(controller, command, state)
        self.assertEqual(resume_settling['LKAS_Request'], 0)
        _, resumed = step(controller, command, state)
        self.assertEqual(resumed['LKAS_Request'], 1)

  def test_coop_2_frame_rate_limit_yield_and_tightened_stall_guard(self):
    # 1. Driver outrunning rate cap (opposing torque > deadzone OR opposing rate > 35 deg/s) yields on frame 2.
    for trq, rate in ((120.0, 15.0), (10.0, 42.0)):
      with self.subTest(trq=trq, rate=rate):
        _, controller, command, state = _setup_coop_controller(CAR.SUBARU_LEGACY_2025, coop_enabled=True)
        command.enabled = True
        command.latActive = True
        state.out.vEgo = state.out.vEgoRaw = 15.0
        state.out.standstill = False
        state.out.steeringAngleDeg = 10.0
        state.out.steeringTorque = 0.0
        state.out.steeringRateDeg = 0.0
        command.actuators.steeringAngleDeg = 10.0
        controller.apply_angle_last = 10.0
        _, d0 = step(controller, command, state)
        self.assertEqual(d0['LKAS_Request'], 1)

        # Simulate wheel 3.2 deg ahead of apply_angle_last while driver pushes/unwinds further away (err < 0, trq/rate > 0).
        controller.apply_angle_last = 10.0
        state.out.steeringAngleDeg = 13.2
        state.out.steeringTorque = trq
        state.out.steeringRateDeg = rate
        _, d1 = step(controller, command, state)
        self.assertEqual(d1['LKAS_Request'], 1)
        self.assertEqual(controller.coop_lag_frames, 1)

        controller.apply_angle_last = 10.0
        state.out.steeringAngleDeg = 13.2
        _, d2 = step(controller, command, state)
        self.assertEqual(d2['LKAS_Request'], 0)
        self.assertTrue(controller.angle_handoff_active)

    # Hands-off normal model turn with same-sign rate > 35 deg/s (rate * err >= 0) must NOT falsely yield.
    _, controller, command, state = _setup_coop_controller(CAR.SUBARU_LEGACY_2025, coop_enabled=True)
    command.enabled = True
    command.latActive = True
    state.out.vEgo = state.out.vEgoRaw = 15.0
    state.out.standstill = False
    state.out.steeringAngleDeg = 10.0
    state.out.steeringTorque = 0.0
    state.out.steeringRateDeg = 0.0
    command.actuators.steeringAngleDeg = 10.0
    _, d0 = step(controller, command, state)
    self.assertEqual(d0['LKAS_Request'], 1)
    for _ in range(3):
      controller.apply_angle_last = 13.5
      state.out.steeringAngleDeg = 10.0
      state.out.steeringTorque = 10.0
      state.out.steeringRateDeg = 42.0  # err = +3.5, rate = +42 -> same sign (model leading wheel)
      command.actuators.steeringAngleDeg = 13.5
      _, d_ok = step(controller, command, state)
      self.assertEqual(d_ok['LKAS_Request'], 1)
      self.assertEqual(controller.coop_lag_frames, 0)

    # 2. Tightened EPS stall guard: immediate yield at > 7.0 deg error; 4 frames at > 5.0 deg error.
    _, ctrl_7, cmd_7, st_7 = _setup_coop_controller(CAR.SUBARU_LEGACY_2025, coop_enabled=True)
    st_7.out.vEgo = st_7.out.vEgoRaw = 15.0
    st_7.out.standstill = False
    st_7.out.steeringAngleDeg = 0.0
    cmd_7.actuators.steeringAngleDeg = 0.0
    _, d_init = step(ctrl_7, cmd_7, st_7)
    self.assertEqual(d_init['LKAS_Request'], 1)
    ctrl_7.apply_angle_last = 0.0
    st_7.out.steeringAngleDeg = 7.2
    _, d_imm = step(ctrl_7, cmd_7, st_7)
    self.assertEqual(d_imm['LKAS_Request'], 0)

    _, ctrl_5, cmd_5, st_5 = _setup_coop_controller(CAR.SUBARU_LEGACY_2025, coop_enabled=True)
    st_5.out.vEgo = st_5.out.vEgoRaw = 15.0
    st_5.out.standstill = False
    st_5.out.steeringAngleDeg = 0.0
    cmd_5.actuators.steeringAngleDeg = 0.0
    _, _ = step(ctrl_5, cmd_5, st_5)
    for f in range(4):
      ctrl_5.apply_angle_last = 0.0
      st_5.out.steeringAngleDeg = 5.5
      _, d_f = step(ctrl_5, cmd_5, st_5)
      self.assertEqual(d_f['LKAS_Request'], 1 if f < 3 else 0)

  def test_coop_fast_turn_yields_to_handoff_before_eps_servo_chatter(self):
    _, controller, command, state = _setup_coop_controller(CAR.SUBARU_LEGACY_2025, coop_enabled=True)
    command.enabled = True
    command.latActive = True
    state.out.vEgo = state.out.vEgoRaw = 1.0
    state.out.standstill = False
    state.out.steeringAngleDeg = -30.0
    state.out.steeringTorque = 0.0
    state.out.steeringRateDeg = 0.0
    command.actuators.steeringAngleDeg = -30.0
    controller.apply_angle_last = -30.0
    _, d0 = step(controller, command, state)
    self.assertEqual(d0['LKAS_Request'], 1)

    # Low torque, slow rate, or opposing sign must NOT trigger fast-turn yield.
    for rate, trq in ((-95.0, -80.0), (-50.0, -160.0), (-95.0, 120.0)):
      state.out.steeringRateDeg = rate
      state.out.steeringTorque = trq
      state.out.steeringAngleDeg = -31.0
      controller.apply_angle_last = -31.0
      _, dn = step(controller, command, state)
      self.assertEqual(dn['LKAS_Request'], 1)
      self.assertEqual(controller.coop_lag_frames, 0)
      self.assertFalse(controller.angle_handoff_active)

    # Same-direction fast crank (|rate| > 75 deg/s, |trq| > 100 CAN) yields on frame 2 even with zero angle error.
    state.out.steeringRateDeg = -95.0
    state.out.steeringTorque = -160.0
    state.out.steeringAngleDeg = -32.0
    controller.apply_angle_last = -32.0
    _, d1 = step(controller, command, state)
    self.assertEqual(d1['LKAS_Request'], 1)
    self.assertEqual(controller.coop_lag_frames, 1)

    state.out.steeringAngleDeg = -34.0
    controller.apply_angle_last = -34.0
    _, d2 = step(controller, command, state)
    self.assertEqual(d2['LKAS_Request'], 0)
    self.assertTrue(controller.angle_handoff_active)
    self.assertEqual(controller.coop_lag_frames, 0)

    # Settles cleanly back to engaged once wheel rate <= 8 deg/s and torque <= 175 CAN.
    state.out.steeringRateDeg = -2.0
    state.out.steeringTorque = -50.0
    state.out.steeringAngleDeg = -90.0
    command.actuators.steeringAngleDeg = -90.0
    _, d_wait = step(controller, command, state)
    self.assertEqual(d_wait['LKAS_Request'], 0)
    _, d_resumed = step(controller, command, state)
    self.assertEqual(d_resumed['LKAS_Request'], 1)
    self.assertFalse(controller.angle_handoff_active)
