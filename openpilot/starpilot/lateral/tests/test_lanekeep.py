import math
from types import SimpleNamespace
import unittest

from openpilot.selfdrive.controls.lib.lanekeep import (
  BSD_MAX_LAT_ACCEL,
  DT_CTRL,
  LKA_MAX_DELTA_CURV,
  LKA_MAX_LAT_ACCEL,
  LKA_OUTSIDE_CURVE_MAX_LAT_ACCEL,
  LKA_STEEP_MAX_LAT_ACCEL,
  LKA_STRAIGHTEN_MIN_D_M,
  LaneKeepAlert,
  LaneKeepController,
  _update_line_visibility,
  compute_lka_guided_curvature,
)


def _line(y0: float, road_curvature: float = 0.0, slope: float = 0.0):
  xs = [0.0, 10.0, 20.0, 30.0]
  ys = [y0 + slope * x + 0.5 * road_curvature * x * x for x in xs]
  return SimpleNamespace(x=xs, y=ys)


def _model(left_y: float = -1.8, right_y: float = 1.8, left_prob: float = 0.9, right_prob: float = 0.9,
           desired_curvature: float = 0.0, road_curvature: float | None = None,
           left_std: float = 0.05, right_std: float = 0.05,
           left_slope: float = 0.0, right_slope: float = 0.0):
  curv = desired_curvature if road_curvature is None else road_curvature
  return SimpleNamespace(
    laneLineProbs=[0.0, left_prob, right_prob, 0.0],
    laneLineStds=[0.1, left_std, right_std, 0.1],
    laneLines=[_line(-3.6, curv), _line(left_y, curv, left_slope), _line(right_y, curv, right_slope), _line(3.6, curv)],
    roadEdges=[_line(-3.0, curv), _line(3.0, curv)],
    roadEdgeStds=[0.2, 0.2],
    action=SimpleNamespace(desiredCurvature=desired_curvature),
  )


class TestLaneKeepController(unittest.TestCase):
  def test_standby_and_left_boundary_trigger(self):
    lka = LaneKeepController()
    # Centered in lane at 30 mph (~13.4 m/s): standby with white lines (1).
    lka.update(_model(left_y=-1.8, right_y=1.8), v_ego=13.4, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertFalse(lka.active)
    self.assertEqual(lka.left_line_state, 1)
    self.assertEqual(lka.right_line_state, 1)
    self.assertEqual(lka.desired_curvature, 0.0)

    # Drift across left painted line (d_left = -0.04 < 0.02 - 0.04): triggers amber left nudge (>0 curvature right).
    lka.update(_model(left_y=-0.92, right_y=2.6), v_ego=13.4, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertTrue(lka.active)
    self.assertEqual(lka.left_line_state, 3)
    self.assertGreater(lka.desired_curvature, 0.0)
    self.assertTrue(math.isfinite(lka.desired_curvature))

    # MADS/ACC active centering takes priority and resets LKA.
    lka.update(_model(left_y=-0.92, right_y=2.6), v_ego=13.4, steering_angle_deg=0.0, steering_torque=0.0, lat_active=True)
    self.assertFalse(lka.active)
    self.assertEqual(lka.left_line_state, 0)
    self.assertEqual(lka.desired_curvature, 0.0)

  def test_line_visibility_threshold_and_asymmetric_debounce(self):
    lka = LaneKeepController()
    # Below 0.55 threshold stays invisible on startup.
    lka.update(_model(left_prob=0.50, right_prob=0.50), v_ego=13.4, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertEqual(lka.left_line_state, 0)
    self.assertEqual(lka.right_line_state, 0)

    # Fresh controller at >= 0.55 becomes visible immediately; hysteresis [0.40, 0.55) keeps it visible.
    lka = LaneKeepController()
    lka.update(_model(left_prob=0.55, right_prob=0.60), v_ego=13.4, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertEqual(lka.left_line_state, 1)
    self.assertEqual(lka.right_line_state, 1)

    for _ in range(30):
      lka.update(_model(left_prob=0.45, right_prob=0.60), v_ego=13.4, steering_angle_deg=0.0, steering_torque=0.0)
      self.assertEqual(lka.left_line_state, 1)

    # Dropping below 0.40 holds for 0.25s (25 ticks) before dropping, and brief recovery resets the off timer.
    for _ in range(20):
      lka.update(_model(left_prob=0.39, right_prob=0.60), v_ego=13.4, steering_angle_deg=0.0, steering_torque=0.0)
      self.assertEqual(lka.left_line_state, 1)
    lka.update(_model(left_prob=0.45, right_prob=0.60), v_ego=13.4, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertEqual(lka.left_line_state, 1)

    for _ in range(24):
      lka.update(_model(left_prob=0.35, right_prob=0.60), v_ego=13.4, steering_angle_deg=0.0, steering_torque=0.0)
      self.assertEqual(lka.left_line_state, 1)
    lka.update(_model(left_prob=0.35, right_prob=0.60), v_ego=13.4, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertEqual(lka.left_line_state, 0)
    self.assertEqual(lka.right_line_state, 1)

    # Once hidden, probs in [0.40, 0.55) stay hidden and >= 0.55 must hold for 1.0s (100 ticks) to reappear.
    for _ in range(10):
      lka.update(_model(left_prob=0.50, right_prob=0.60), v_ego=13.4, steering_angle_deg=0.0, steering_torque=0.0)
      self.assertEqual(lka.left_line_state, 0)
    for _ in range(99):
      lka.update(_model(left_prob=0.65, right_prob=0.60), v_ego=13.4, steering_angle_deg=0.0, steering_torque=0.0)
      self.assertEqual(lka.left_line_state, 0)
    lka.update(_model(left_prob=0.65, right_prob=0.60), v_ego=13.4, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertEqual(lka.left_line_state, 1)

  def test_line_offset_shifts_trigger_boundary(self):
    # At left_y=-1.01 (d_left = 0.05m >= 0.02m): default offset 0 stays standby; +3 in (+0.0762m -> 0.0962m) triggers early.
    lka = LaneKeepController()
    for _ in range(10):
      lka.update(_model(left_y=-1.01, right_y=2.6), v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0, line_offset_in=0.0)
    self.assertFalse(lka.active)
    self.assertEqual(lka.left_line_state, 1)

    lka.update(_model(left_y=-1.01, right_y=2.6), v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0, line_offset_in=3.0)
    self.assertTrue(lka.active)
    self.assertEqual(lka.left_line_state, 3)

    # At left_y=-0.92 (d_left = -0.04m < 0.02m): default offset triggers; -3 in (-0.0762m -> -0.0562m) delays assist.
    lka_neg = LaneKeepController()
    for _ in range(10):
      lka_neg.update(_model(left_y=-0.92, right_y=2.6), v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0, line_offset_in=-3.0)
    self.assertFalse(lka_neg.active)
    self.assertEqual(lka_neg.left_line_state, 1)

    lka_neg.update(_model(left_y=-0.92, right_y=2.6), v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0, line_offset_in=0.0)
    self.assertTrue(lka_neg.active)
    self.assertEqual(lka_neg.left_line_state, 3)

  def test_inward_driver_torque_releases_immediately(self):
    lka = LaneKeepController()
    for _ in range(5):
      lka.update(_model(left_y=-0.92, right_y=2.6), v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertTrue(lka.active)
    self.assertEqual(lka.left_line_state, 3)
    self.assertGreater(lka.desired_curvature, 0.0)

    # Driver steers right (negative CAN torque, inward away from left line) above 65 CAN units for 50 ms.
    for _ in range(5):
      lka.update(_model(left_y=-0.92, right_y=2.6), v_ego=18.0, steering_angle_deg=0.0, steering_torque=-70.0)
    self.assertFalse(lka.active)
    self.assertEqual(lka.desired_curvature, 0.0)
    # Amber line visual hold remains active without holding actuator torque.
    self.assertEqual(lka.left_line_state, 3)

    # Releasing inward torque holds brief 0.35s anti-chatter cooldown (34 ticks), then resumes on tick 35.
    for _ in range(34):
      lka.update(_model(left_y=-0.92, right_y=2.6), v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0)
      self.assertFalse(lka.active)
    lka.update(_model(left_y=-0.92, right_y=2.6), v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertTrue(lka.active)
    self.assertGreater(lka.desired_curvature, 0.0)

    # Opposing outward torque <= 230 stays active briefly (below 0.55s sustained yield exit); > 230 overrides.
    for _ in range(6):
      lka.update(_model(left_y=-0.92, right_y=2.6), v_ego=18.0, steering_angle_deg=0.0, steering_torque=210.0)
    self.assertTrue(lka.active)
    for _ in range(6):
      lka.update(_model(left_y=-0.92, right_y=2.6), v_ego=18.0, steering_angle_deg=0.0, steering_torque=240.0)
    self.assertFalse(lka.active)
    lka.update(_model(left_y=-0.92, right_y=2.6), v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertFalse(lka.active)  # Latched 1.20s cooldown holds after outward override

  def test_curve_holding_allows_outside_line_nudge_and_releases_on_extra_inward_torque(self):
    lka = LaneKeepController()
    # Driver holds steady -175 CAN torque around a right curve before drifting onto the outside left line.
    for _ in range(40):
      lka.update(_model(left_y=-1.4, right_y=2.2, desired_curvature=0.0045),
                 v_ego=18.5, steering_angle_deg=-10.0, steering_torque=-175.0)
    self.assertFalse(lka.active)

    # Crossing left line while still holding ~-180 CAN torque engages outside-line assist instead of locking out.
    for _ in range(5):
      lka.update(_model(left_y=-0.92, right_y=2.6, desired_curvature=0.0045),
                 v_ego=18.5, steering_angle_deg=-10.5, steering_torque=-180.0)
    self.assertTrue(lka.active)
    self.assertGreater(lka.desired_curvature, 0.0)
    self.assertLess(lka.assist_torque_baseline, -150.0)

    # Adding >55 CAN torque further inward on top of the held curve baseline releases immediately.
    for _ in range(5):
      lka.update(_model(left_y=-0.92, right_y=2.6, desired_curvature=0.0045),
                 v_ego=18.5, steering_angle_deg=-11.0, steering_torque=-240.0)
    self.assertFalse(lka.active)
    self.assertEqual(lka.desired_curvature, 0.0)

    # Mirror case: left curve holding +150 CAN torque while drifting wide across the right line.
    lka_right = LaneKeepController()
    for _ in range(40):
      lka_right.update(_model(left_y=-2.2, right_y=1.4, desired_curvature=-0.0035),
                       v_ego=16.0, steering_angle_deg=10.0, steering_torque=150.0)
    for _ in range(5):
      lka_right.update(_model(left_y=-2.6, right_y=0.84, desired_curvature=-0.0035),
                       v_ego=16.0, steering_angle_deg=10.5, steering_torque=165.0)
    self.assertTrue(lka_right.active)
    self.assertLess(lka_right.desired_curvature, 0.0)

  def test_mild_inside_apex_buffer(self):
    # Gentle bend (curv 0.0010 < 0.0015) keeps normal +0.02m margin and catches at d_right=-0.04m (right_y=0.84).
    lka_gentle = LaneKeepController()
    for _ in range(3):
      lka_gentle.update(_model(left_y=-2.6, right_y=0.84, desired_curvature=0.0010),
                        v_ego=18.0, steering_angle_deg=-3.0, steering_torque=0.0)
    self.assertTrue(lka_gentle.active)

    # Real curve (curv 0.003 > 0.0015) gives 0.08m apex allowance (+0.02 -> -0.06):
    # stays quiet at d_right=-0.03m (right_y=0.85), triggers cleanly once at d_right=-0.11m (right_y=0.77).
    lka_curve = LaneKeepController()
    for _ in range(8):
      lka_curve.update(_model(left_y=-2.6, right_y=0.85, desired_curvature=0.003),
                       v_ego=18.0, steering_angle_deg=-8.0, steering_torque=0.0)
    self.assertFalse(lka_curve.active)
    for _ in range(3):
      lka_curve.update(_model(left_y=-2.6, right_y=0.77, desired_curvature=0.003),
                       v_ego=18.0, steering_angle_deg=-8.0, steering_torque=0.0)
    self.assertTrue(lka_curve.active)

  def test_aol_shared_line_visibility_debounce_timing(self):
    vis, timer = _update_line_visibility(None, 0.0, 0.60, DT_CTRL)
    self.assertTrue(vis)

    # Brief <0.40 dip under 0.25s holds True and resets timer on recovery into [0.40, 0.55).
    for _ in range(24):
      vis, timer = _update_line_visibility(vis, timer, 0.35, DT_CTRL)
      self.assertTrue(vis)
    vis, timer = _update_line_visibility(vis, timer, 0.45, DT_CTRL)
    self.assertTrue(vis)
    self.assertEqual(timer, 0.0)

    # Sustained <0.40 for 0.25s drops cleanly, then requires 1.0s at >=0.55 to return.
    for _ in range(24):
      vis, timer = _update_line_visibility(vis, timer, 0.35, DT_CTRL)
      self.assertTrue(vis)
    vis, timer = _update_line_visibility(vis, timer, 0.35, DT_CTRL)
    self.assertFalse(vis)

    for _ in range(99):
      vis, timer = _update_line_visibility(vis, timer, 0.60, DT_CTRL)
      self.assertFalse(vis)
    vis, timer = _update_line_visibility(vis, timer, 0.60, DT_CTRL)
    self.assertTrue(vis)

  def test_hands_off_escalation_5s_10s_15s_and_reset(self):
    lka = LaneKeepController()
    drifting = _model(left_y=-0.92, right_y=2.6)

    # 0..4.99s: active nudging without warning
    for _ in range(499):
      lka.update(drifting, v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertEqual(lka.alert, LaneKeepAlert.NONE)

    # 5.0s..9.99s: visual-only 5s warning
    lka.update(drifting, v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertEqual(lka.alert, LaneKeepAlert.KEEP_HANDS_ON_WHEEL)
    for _ in range(499):
      lka.update(drifting, v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertEqual(lka.alert, LaneKeepAlert.KEEP_HANDS_ON_WHEEL)

    # 10.0s..14.99s: intermediary soft bouncy chime alert while still active
    lka.update(drifting, v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertEqual(lka.alert, LaneKeepAlert.KEEP_HANDS_ON_WHEEL_CHIME)
    self.assertTrue(lka.active)
    for _ in range(499):
      lka.update(drifting, v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertEqual(lka.alert, LaneKeepAlert.KEEP_HANDS_ON_WHEEL_CHIME)

    # 15.0s: lockout stops nudging and escalates to urgent OFF alert
    lka.update(drifting, v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertEqual(lka.alert, LaneKeepAlert.EMERGENCY_DEPARTURE)
    self.assertFalse(lka.nudge_active)

    # Once smoothed curvature settles at lane center, >= 85 CAN torque for 0.12s clears lockout & alert
    centered = _model(left_y=-1.8, right_y=1.8)
    for _ in range(50):
      lka.update(centered, v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertFalse(lka.active)
    for _ in range(15):
      lka.update(centered, v_ego=18.0, steering_angle_deg=0.0, steering_torque=90.0)
    self.assertEqual(lka.alert, LaneKeepAlert.NONE)

  def test_ttc_hilly_noise_at_5_to_6_inches_suppressed_while_line_margin_triggers(self):
    lka = LaneKeepController()
    # Brief vision horizon shift (~0.10s) moving from d_r=+0.21m -> +0.15m stays quiet (~6 inches off line).
    for _ in range(5):
      lka.update(_model(left_y=-1.40, right_y=1.09), v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0, model_updated=True)
    for tick in range(10):
      lka.update(_model(left_y=-1.40, right_y=1.03), v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0, model_updated=(tick % 5 == 0))
    self.assertFalse(lka.active)
    self.assertEqual(lka.right_line_state, 1)

    # Real crossing past standard margin (d_r = -0.05m < 0.02m, 2.83m lane) still triggers immediately.
    lka.update(_model(left_y=-2.0, right_y=0.83), v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0, model_updated=True)
    self.assertTrue(lka.active)
    self.assertEqual(lka.right_line_state, 3)

  def test_encroached_vision_jitter_stays_smooth_and_reaches_15s_lockout(self):
    lka = LaneKeepController()
    # Tire stays outside the left line (-0.88 .. -0.92m) with 20 Hz +-2cm vision jitter causing d_dot swings > +0.05 m/s.
    lockout_step = None
    for tick in range(1550):
      phase = (tick // 5) % 2
      left_y = -0.88 if phase == 0 else -0.92
      lka.update(_model(left_y=left_y, right_y=2.6), v_ego=20.0, steering_angle_deg=0.0,
                 steering_torque=0.0, model_updated=(tick % 5 == 0))
      if lka.alert == LaneKeepAlert.EMERGENCY_DEPARTURE:
        lockout_step = tick
        break
      self.assertTrue(lka.active, f"pulsed off at tick {tick}")
      self.assertGreater(lka.desired_curvature, 0.0)
    self.assertIsNotNone(lockout_step)
    self.assertLessEqual(lockout_step, 1505)

  def test_mid_departure_light_drag_does_not_release_straighten(self):
    lka = LaneKeepController()
    # Drift deep across left line with light hand drag (+77 CAN) and small +0.03 m/s noise (seg 22 scenario).
    for tick in range(25):
      left_y = -0.635 + (0.0015 if tick % 5 == 0 else 0.0)
      lka.update(_model(left_y=left_y, right_y=2.8), v_ego=17.5, steering_angle_deg=-3.0,
                 steering_torque=77.0, model_updated=(tick % 5 == 0))
      self.assertTrue(lka.active)
      self.assertGreater(lka.desired_curvature, 0.0)

    # Once deliberately holding > 95 CAN torque after recovering back near d_thresh, straighten releases cleanly.
    for tick in range(10):
      lka.update(_model(left_y=-1.01 + tick * 0.002, right_y=2.6), v_ego=17.5, steering_angle_deg=0.0,
                 steering_torque=100.0, model_updated=(tick % 5 == 0))
    self.assertFalse(lka.active)

  def test_cornering_gate_30deg_and_unwind_cooldown(self):
    lka = LaneKeepController()
    # 29 deg stays below the 30 deg gate: standby lines remain visible and triggers stay armed.
    lka.update(_model(left_y=-1.8, right_y=1.8), v_ego=18.0, steering_angle_deg=29.0, steering_torque=0.0)
    self.assertEqual(lka.left_line_state, 1)
    self.assertEqual(lka.right_line_state, 1)

    # Crossing >= 30 deg hides standby lines and blocks triggers.
    lka.update(_model(left_y=-0.92, right_y=2.6), v_ego=18.0, steering_angle_deg=30.0, steering_torque=0.0)
    self.assertFalse(lka.active)
    self.assertEqual(lka.left_line_state, 0)
    self.assertEqual(lka.right_line_state, 0)

    # Unwinding back to 0 deg holds cornering suppression for 1.5s before re-arming.
    for _ in range(149):
      lka.update(_model(left_y=-0.92, right_y=2.6), v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0)
      self.assertFalse(lka.active)
      self.assertEqual(lka.left_line_state, 0)
    lka.update(_model(left_y=-0.92, right_y=2.6), v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertTrue(lka.active)
    self.assertEqual(lka.left_line_state, 3)

  def test_receding_entry_guard_blocks_post_turn_unwind_trigger(self):
    lka = LaneKeepController()
    # Pinched near the right line during a suppressed turn, then unwinding cooldown expires while already moving back
    # toward lane center (d_right < 0.02m but d_dot_right >= +0.06 m/s): must not start a fresh post-turn episode.
    for tick in range(150):
      ang = -35.0 if tick == 0 else 0.0
      lka.update(_model(left_y=-2.2, right_y=0.72), v_ego=17.5, steering_angle_deg=ang,
                 steering_torque=0.0, model_updated=(tick % 5 == 0))
    self.assertFalse(lka.active)

    # Cornering cooldown clears on the next tick while d_right is still < 0.02m (right_y=0.73..0.88)
    # and the car is receding rapidly back into the lane (+0.28 m/s).
    for tick in range(1, 13):
      y_r = 0.72 + tick * 0.014
      for sub in range(5):
        lka.update(_model(left_y=-2.2, right_y=y_r, right_slope=0.28 / 17.5), v_ego=17.5, steering_angle_deg=0.0,
                   steering_torque=0.0, model_updated=(sub == 0))
        self.assertFalse(lka.active)
        self.assertEqual(lka.right_line_state, 1)

    # Once lateral drift settles (d_dot_right ~ 0) while still within d_thresh (right_y=0.89 -> d_right=+0.01m), triggers normally.
    for tick in range(80):
      lka.update(_model(left_y=-2.2, right_y=0.89), v_ego=17.5, steering_angle_deg=0.0,
                 steering_torque=0.0, model_updated=(tick % 5 == 0))
    self.assertTrue(lka.active)
    self.assertEqual(lka.right_line_state, 3)

  def test_guided_curvature_no_ratchet_and_smooth_unwind(self):
    v_ego = 25.0  # ~56 mph
    max_inward_push = LKA_MAX_LAT_ACCEL / (v_ego * v_ego)

    # 1. Zero ratcheting: anchor stays frozen at entry and guided never exceeds anchor + max_inward_push.
    entry_anchor = -0.0002
    cur_c = entry_anchor
    anchor = entry_anchor
    lka_c = -0.00035
    for _ in range(100):
      guided, anchor = compute_lka_guided_curvature(
        current_curvature=cur_c,
        anchor_curvature=anchor,
        lka_desired_curvature=lka_c,
        d_dot=0.0,
        v_ego=v_ego,
        nudge_right=False,
      )
      self.assertEqual(anchor, entry_anchor)
      self.assertGreaterEqual(guided, entry_anchor - max_inward_push - 1e-9)
      cur_c = guided
    self.assertAlmostEqual(cur_c, entry_anchor + lka_c, places=7)

    # 2. Strictly one-way (0% outward pull) when driver is already steering more inward than anchor + push.
    guided_in, anchor_in = compute_lka_guided_curvature(
      current_curvature=-0.0012,
      anchor_curvature=0.0,
      lka_desired_curvature=-0.0003,
      d_dot=0.0,
      v_ego=v_ego,
      nudge_right=False,
    )
    self.assertEqual(guided_in, -0.0012)
    self.assertEqual(anchor_in, 0.0)

    # 3. Downward-only anchor tracking when driver steers outward keeps push bounded from new outward angle.
    guided_out, anchor_out = compute_lka_guided_curvature(
      current_curvature=0.0003,
      anchor_curvature=0.0,
      lka_desired_curvature=-0.0008,
      d_dot=0.0,
      v_ego=v_ego,
      nudge_right=False,
    )
    self.assertAlmostEqual(anchor_out, 0.0003, places=9)
    self.assertAlmostEqual(guided_out, 0.0003 - max_inward_push, places=9)

    # 4. Zero ratchet even when still outside boundary (d_err > 0.02): once lka_desired_curvature drops to 0,
    #    guided unwinds cleanly back to anchor instead of staying trapped at current_curvature.
    guided_unwind, _ = compute_lka_guided_curvature(
      current_curvature=-0.0004,
      anchor_curvature=0.0,
      lka_desired_curvature=0.0,
      d_dot=0.0,
      v_ego=v_ego,
      nudge_right=False,
      lka_peak_curvature=-0.0005,
      d_err=0.08,
    )
    self.assertAlmostEqual(guided_unwind, 0.0, places=9)

  def test_driver_steering_resets_30s_window_before_warning(self):
    lka = LaneKeepController()
    drifting = _model(left_y=-0.92, right_y=2.6)
    centered = _model(left_y=-1.8, right_y=1.8)

    # Accumulate 3.5s of active nudging (< 5.0s warning threshold): no alert yet.
    for _ in range(350):
      lka.update(drifting, v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertEqual(lka.alert, LaneKeepAlert.NONE)

    # Return to lane center and apply genuine driver steering (>= 85 CAN for 0.12s): resets 30s rolling window cleanly.
    for _ in range(30):
      lka.update(centered, v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0)
    for _ in range(15):
      lka.update(centered, v_ego=18.0, steering_angle_deg=0.0, steering_torque=95.0)
    self.assertEqual(lka._window_active_dt, 0.0)

    # Another 3.5s of nudging within the same 30s span (7.0s total) stays below 5.0s warning.
    for _ in range(350):
      lka.update(drifting, v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertEqual(lka.alert, LaneKeepAlert.NONE)

    # Brief 65 CAN EPS-inertia inward spike (0.06s) during active right-line nudge must NOT clear hands-off tracking
    # (accumulates ~5.0s + 0.37s pause = ~5.4s, well before a 2.5s + 5.0s = 7.5s post-reset warning).
    lka_inertia = LaneKeepController()
    drifting_right = _model(left_y=-2.6, right_y=0.83)
    for tick in range(560):
      tq = 65.0 if 250 <= tick < 256 else 0.0
      lka_inertia.update(drifting_right, v_ego=18.0, steering_angle_deg=0.0, steering_torque=tq)
    self.assertEqual(lka_inertia.alert, LaneKeepAlert.KEEP_HANDS_ON_WHEEL)

  def test_controlsd_lka_branch_binds_required_locals(self):
    import ast
    import builtins
    from pathlib import Path

    controlsd_path = Path(__file__).resolve().parents[3] / "selfdrive" / "controls" / "controlsd.py"
    tree = ast.parse(controlsd_path.read_text(encoding="utf-8"), filename=str(controlsd_path))
    controls_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Controls")
    state_control = next(n for n in controls_cls.body if isinstance(n, ast.FunctionDef) and n.name == "state_control")

    lka_ifs = [
      n for n in state_control.body
      if isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id == "lka_actuating"
    ]
    self.assertGreaterEqual(len(lka_ifs), 2)
    lka_if = lka_ifs[-1]
    if_idx = state_control.body.index(lka_if)

    module_defs = set(dir(builtins)) | {"__name__", "__file__", "__doc__"}
    for n in tree.body:
      if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        module_defs.add(n.name)
      elif isinstance(n, ast.Import):
        for a in n.names:
          module_defs.add(a.asname or a.name.split(".")[0])
      elif isinstance(n, ast.ImportFrom):
        for a in n.names:
          module_defs.add(a.asname or a.name)
      elif isinstance(n, ast.Assign):
        for target in n.targets:
          for sub in ast.walk(target):
            if isinstance(sub, ast.Name):
              module_defs.add(sub.id)
      elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
        module_defs.add(n.target.id)

    def _assigned_locals(stmts):
      names = set()
      for stmt in stmts:
        for node in ast.walk(stmt):
          if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
          elif isinstance(node, ast.Import):
            for a in node.names:
              names.add(a.asname or a.name.split(".")[0])
          elif isinstance(node, ast.ImportFrom):
            for a in node.names:
              names.add(a.asname or a.name)
      return names

    def _loaded_locals(stmts):
      names = set()
      for stmt in stmts:
        for node in ast.walk(stmt):
          if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            names.add(node.id)
      return names

    prior_assigned = _assigned_locals(state_control.body[:if_idx]) | {arg.arg for arg in state_control.args.args}
    body_assigned = _assigned_locals(lka_if.body)
    else_assigned = _assigned_locals(lka_if.orelse)
    post_loaded = _loaded_locals(state_control.body[if_idx + 1:])

    for required in ("factor", "new_desired_curvature", "assist_ready", "turn_admitted"):
      self.assertIn(required, body_assigned, f"{required} missing from `if lka_actuating:` branch")
      self.assertIn(required, else_assigned, f"{required} missing from `else:` branch")

    # lane_base_curvature is only read when self.last_lane_centering_result is set (inside `else:`).
    only_else = (else_assigned - body_assigned - prior_assigned - {"lane_base_curvature"}) & post_loaded
    self.assertEqual(only_else, set(), f"Locals bound only in `else:` and read later: {sorted(only_else)}")

    # Every symbol referenced inside LKA state_control branches must be defined or imported.
    for node in state_control.body:
      if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id in ("lka_can_run", "lka_actuating"):
        node_idx = state_control.body.index(node)
        scope_prior = _assigned_locals(state_control.body[:node_idx]) | {arg.arg for arg in state_control.args.args}
        branch_loaded = _loaded_locals(node.body)
        branch_assigned = _assigned_locals(node.body)
        undefined = branch_loaded - (scope_prior | branch_assigned | module_defs)
        self.assertEqual(undefined, set(), f"Undefined symbol(s) in `if {node.test.id}:`: {sorted(undefined)}")

  def test_confirmed_recede_releases_promptly_without_chatter_and_catches_redrift(self):
    lka = LaneKeepController()
    # 1. Start and hold an active left-line departure nudge (d_left = -0.05m).
    for tick in range(30):
      lka.update(_model(left_y=-0.91, right_y=2.6), v_ego=18.0, steering_angle_deg=0.0,
                 steering_torque=0.0, model_updated=(tick % 5 == 0))
    self.assertTrue(lka.active)
    self.assertGreater(lka.desired_curvature, 0.0)
    prev_window_active = lka._window_active_dt
    self.assertGreater(prev_window_active, 0.0)

    # 2. Vehicle steers/drifts cleanly back into the lane (+0.01m per 50ms = +0.20 m/s) with light hands-on
    #    while still inside d_thresh = +0.07m: confirmed recede drops active assist promptly, keeps amber HUD hold,
    #    and does NOT clear 30s window.
    released_step = None
    left_y = -0.91
    for step in range(10):
      left_y -= 0.01
      for sub in range(5):
        lka.update(_model(left_y=left_y, right_y=2.6, left_slope=-0.20 / 18.0), v_ego=18.0, steering_angle_deg=0.0,
                   steering_torque=-45.0, model_updated=(sub == 0))
        if released_step is None and not lka.active:
          released_step = step * 5 + sub
    self.assertIsNotNone(released_step)
    self.assertEqual(lka.desired_curvature, 0.0)
    self.assertEqual(lka.left_line_state, 3)
    self.assertGreater(lka._window_active_dt, 0.0)

    # 3. Brief flat/slow crawl still near the line (d_left ~ +0.03m < +0.07m) immediately after release must not chatter back on.
    for tick in range(25):
      lka.update(_model(left_y=-0.99, right_y=2.6), v_ego=18.0, steering_angle_deg=0.0,
                 steering_torque=0.0, model_updated=(tick % 5 == 0))
      self.assertFalse(lka.active)

    # 4. Genuine outward re-drift (-0.012m per 50ms = -0.24 m/s) breaks the recede cooldown early and re-engages LKA.
    reengaged = False
    left_y = -0.99
    for _ in range(10):
      left_y += 0.012
      for sub in range(5):
        lka.update(_model(left_y=left_y, right_y=2.6, left_slope=0.24 / 18.0), v_ego=18.0, steering_angle_deg=0.0,
                   steering_torque=0.0, model_updated=(sub == 0))
        if lka.active:
          reengaged = True
    self.assertTrue(reengaged)
    self.assertGreater(lka.desired_curvature, 0.0)

  def test_guided_curvature_unwinds_lka_added_angle_without_pulling_driver_outward(self):
    v_ego = 25.0
    # 1. When current_curvature is within lka_peak_curvature (added by LKA itself), guided unwinds back toward anchor as d_dot -> 0.
    anchor = 0.0
    lka_peak = 0.0005
    guided_unwound, anchor_out = compute_lka_guided_curvature(
      current_curvature=0.00045,
      anchor_curvature=anchor,
      lka_desired_curvature=0.0001,
      d_dot=0.0,
      v_ego=v_ego,
      nudge_right=True,
      lka_peak_curvature=lka_peak,
    )
    self.assertEqual(anchor_out, 0.0)
    self.assertAlmostEqual(guided_unwound, 0.0001, places=7)

    # 2. If driver actively turned further inward beyond lka_peak_curvature, 0% outward pull remains enforced.
    guided_driver, _ = compute_lka_guided_curvature(
      current_curvature=0.0012,
      anchor_curvature=anchor,
      lka_desired_curvature=0.0002,
      d_dot=0.0,
      v_ego=v_ego,
      nudge_right=True,
      lka_peak_curvature=lka_peak,
    )
    self.assertEqual(guided_driver, 0.0012)

    # 3. One-way outside-curve rail supports right turn (+road_curvature) on left boundary up to LKA_OUTSIDE_CURVE_MAX_LAT_ACCEL,
    # while an inside-curve touch (-road_curvature) produces zero outward curve rail.
    outside_guided, _ = compute_lka_guided_curvature(
      current_curvature=0.0,
      anchor_curvature=0.0,
      lka_desired_curvature=0.0002,
      d_dot=0.0,
      v_ego=v_ego,
      nudge_right=True,
      lka_peak_curvature=0.0,
      road_curvature=0.0012,
      d_err=0.10,
    )
    inside_guided, _ = compute_lka_guided_curvature(
      current_curvature=0.0,
      anchor_curvature=0.0,
      lka_desired_curvature=0.0002,
      d_dot=0.0,
      v_ego=v_ego,
      nudge_right=True,
      lka_peak_curvature=0.0,
      road_curvature=-0.0020,
      d_err=0.10,
    )
    self.assertAlmostEqual(inside_guided, 0.0002, places=7)
    self.assertGreater(outside_guided, 0.0010)
    self.assertLessEqual(outside_guided * v_ego * v_ego, LKA_OUTSIDE_CURVE_MAX_LAT_ACCEL + LKA_MAX_LAT_ACCEL + 1e-6)

  def test_closed_loop_hands_off_line_ride_no_bounce_and_escalates_5s_10s_15s(self):
    lka = LaneKeepController()
    v_ego = 25.0  # ~56 mph
    left_y = -0.99
    curv = 0.0
    anchor = 0.0
    peak = 0.0
    was_active = False
    lat_vel_out = 0.15  # positive = drifting outward (left, increasing left_y toward 0, d_left_dot = -lat_vel_out)
    crown_accel_out = 0.08  # gentle road crown / cross-slope holding car leaned lightly against the line
    max_d_left = -99.0
    min_d_left = 99.0
    off_ticks = 0
    alerts_seen = set()

    for tick in range(1600):
      left_y += lat_vel_out * DT_CTRL
      # Straight road kinematics: positive vehicle curvature turns right (inward away from left line)
      lat_vel_out += (crown_accel_out - curv * (v_ego * v_ego)) * DT_CTRL
      right_y = left_y + 3.6
      lka.update(
        _model(left_y=left_y, right_y=right_y, left_slope=lat_vel_out / v_ego, right_slope=lat_vel_out / v_ego),
        v_ego=v_ego,
        steering_angle_deg=0.0,
        steering_torque=0.0,
        model_updated=(tick % 5 == 0),
      )
      alerts_seen.add(lka.alert)
      d_left = -left_y - (lka.w_half + lka.camera_offset)
      min_d_left = min(min_d_left, d_left)
      if lka.active:
        max_d_left = max(max_d_left, d_left)
        if not was_active:
          anchor = curv
          peak = curv
        guided, anchor = compute_lka_guided_curvature(
          current_curvature=curv,
          anchor_curvature=anchor,
          lka_desired_curvature=lka.desired_curvature,
          d_dot=lka._d_dot_left,
          v_ego=v_ego,
          nudge_right=True,
          max_inward_accel=lka.inward_accel_cap,
          lka_peak_curvature=peak,
          road_curvature=0.0,
          d_err=lka.active_d_err,
        )
        peak = max(peak, guided)
        target_curv = max(anchor, guided)
      else:
        if tick > 25 and lka.alert != LaneKeepAlert.EMERGENCY_DEPARTURE:
          off_ticks += 1
        target_curv = 0.0
      was_active = lka.active
      curv += (DT_CTRL / (0.10 + DT_CTRL)) * (target_curv - curv)
      if lka.alert == LaneKeepAlert.EMERGENCY_DEPARTURE:
        break

    # Vehicle should arrest drift and hug the boundary continuously without bouncing across lane center (~0.84m)
    self.assertLess(max_d_left, 0.20)
    self.assertGreater(min_d_left, -0.25)
    self.assertEqual(off_ticks, 0)
    self.assertIn(LaneKeepAlert.KEEP_HANDS_ON_WHEEL, alerts_seen)
    self.assertIn(LaneKeepAlert.KEEP_HANDS_ON_WHEEL_CHIME, alerts_seen)
    self.assertIn(LaneKeepAlert.EMERGENCY_DEPARTURE, alerts_seen)

  def test_closed_loop_outside_curve_line_ride_holds_curve_without_inside_wrong_way_pull(self):
    lka = LaneKeepController()
    v_ego = 25.0
    road_curv = 0.0010  # gentle right bend (~0.625 m/s^2 lateral accel)
    left_y = -1.04
    rel_lat_vel = 0.15  # slow drift outward toward the outside left line (left_y += rel_lat_vel * dt)
    curv = 0.0
    anchor = 0.0
    peak = 0.0
    was_active = False
    min_d_left = 99.0
    recovered_d = -99.0

    for tick in range(600):
      left_y += rel_lat_vel * DT_CTRL
      rel_lat_vel += (road_curv - curv) * (v_ego * v_ego) * DT_CTRL
      lka.update(
        _model(left_y=left_y, right_y=left_y + 3.6, desired_curvature=road_curv,
               left_slope=rel_lat_vel / v_ego, right_slope=rel_lat_vel / v_ego),
        v_ego=v_ego,
        steering_angle_deg=-3.0,
        steering_torque=0.0,
        model_updated=(tick % 5 == 0),
      )
      d_left = -left_y - (lka.w_half + lka.camera_offset)
      min_d_left = min(min_d_left, d_left)
      if tick >= 200:
        recovered_d = max(recovered_d, d_left)
      if lka.active:
        if not was_active:
          anchor = curv
          peak = curv
        guided, anchor = compute_lka_guided_curvature(
          current_curvature=curv,
          anchor_curvature=anchor,
          lka_desired_curvature=lka.desired_curvature,
          d_dot=lka._d_dot_left,
          v_ego=v_ego,
          nudge_right=True,
          max_inward_accel=lka.inward_accel_cap,
          lka_peak_curvature=peak,
          road_curvature=lka.road_curvature,
          d_err=lka.active_d_err,
        )
        peak = max(peak, guided)
        target_curv = max(anchor, guided)
      else:
        target_curv = 0.0
      was_active = lka.active
      curv += (DT_CTRL / (0.10 + DT_CTRL)) * (target_curv - curv)

    # Should arrest outward curve drift and glide smoothly back toward the outside line without exiting the lane
    self.assertGreater(min_d_left, -0.45)
    self.assertGreater(recovered_d, -0.05)
    self.assertGreater(d_left, -0.30)

    # Inside-curve touch (left curve on left line, past -0.06m apex margin at d_left=-0.08m) must never command outward (< 0) curvature
    lka_in = LaneKeepController()
    for tick in range(25):
      lka_in.update(_model(left_y=-0.88, right_y=2.72, desired_curvature=-0.0025),
                    v_ego=v_ego, steering_angle_deg=5.0, steering_torque=0.0, model_updated=(tick % 5 == 0))
    self.assertGreater(lka_in.desired_curvature, 0.0)
    guided_in, _ = compute_lka_guided_curvature(
      current_curvature=0.0,
      anchor_curvature=0.0,
      lka_desired_curvature=lka_in.desired_curvature,
      d_dot=0.0,
      v_ego=v_ego,
      nudge_right=True,
      max_inward_accel=lka_in.inward_accel_cap,
      lka_peak_curvature=0.0,
      road_curvature=-0.0025,
      d_err=lka_in.active_d_err,
    )
    self.assertGreaterEqual(guided_in, 0.0)

  def test_zero_lag_complementary_velocity_and_bias_rejection(self):
    v_ego = 20.0
    # 1. Initialize on a straight line (slope=0).
    lka = LaneKeepController()
    lka.update(_model(left_y=-1.20, right_y=2.40, left_slope=0.0, right_slope=0.0),
               v_ego=v_ego, steering_angle_deg=0.0, steering_torque=0.0, model_updated=True)
    self.assertAlmostEqual(lka._d_dot_left, 0.0, places=6)

    # 2. Sudden heading change toward left line (positive left_slope -> geometric d_dot_left = -v_ego * slope)
    #    reacts immediately on the very first 20 Hz frame (dt_m = 0.05s) without waiting for position differentiation.
    for tick in range(4):
      lka.update(_model(left_y=-1.20, right_y=2.40, left_slope=0.02, right_slope=0.02),
                 v_ego=v_ego, steering_angle_deg=0.0, steering_torque=0.0, model_updated=False)
    lka.update(_model(left_y=-1.20, right_y=2.40, left_slope=0.02, right_slope=0.02),
               v_ego=v_ego, steering_angle_deg=0.0, steering_torque=0.0, model_updated=True)
    self.assertLess(lka._d_dot_left, -0.12)
    self.assertGreater(lka._d_dot_right, 0.12)

    # 3. Static camera yaw bias (constant slope with stationary left_y) washes cleanly back to 0.
    lka_bias = LaneKeepController()
    for tick in range(180):
      lka_bias.update(_model(left_y=-1.20, right_y=2.40, left_slope=0.025, right_slope=0.025),
                      v_ego=v_ego, steering_angle_deg=0.0, steering_torque=0.0, model_updated=(tick % 5 == 0))
    self.assertLess(abs(lka_bias._d_dot_left), 0.05)

    # 4. Sustained real heading velocity stays accurate across 0.5s (no 0.20s decay back to lagged d_pos).
    lka_sust = LaneKeepController()
    y_sust = -1.20
    v_out = 0.30
    lka_sust.update(_model(left_y=y_sust, right_y=y_sust + 3.6, left_slope=v_out / v_ego, right_slope=v_out / v_ego),
                    v_ego=v_ego, steering_angle_deg=0.0, steering_torque=0.0, model_updated=True)
    for _ in range(10):
      y_sust += v_out * 0.05
      for sub in range(5):
        lka_sust.update(_model(left_y=y_sust, right_y=y_sust + 3.6, left_slope=v_out / v_ego, right_slope=v_out / v_ego),
                        v_ego=v_ego, steering_angle_deg=0.0, steering_torque=0.0, model_updated=(sub == 0))
    self.assertLess(lka_sust._d_dot_left, -0.25)

    # 5. Fallback when geom_vel is None (short 2-point line) still tracks via fast TAU_VEL = 0.16s.
    short_line = lambda y0: SimpleNamespace(x=[0.0, 5.0], y=[y0, y0])
    lka_fb = LaneKeepController()
    y_fb = -1.20
    for _ in range(12):
      y_fb += 0.015  # +0.30 m/s outward
      mv_short = SimpleNamespace(
        laneLineProbs=[0.0, 0.9, 0.9, 0.0],
        laneLineStds=[0.1, 0.05, 0.05, 0.1],
        laneLines=[short_line(-3.6), short_line(y_fb), short_line(y_fb + 3.6), short_line(3.6)],
        roadEdges=[short_line(-3.0), short_line(3.0)],
        roadEdgeStds=[0.2, 0.2],
        action=SimpleNamespace(desiredCurvature=0.0),
      )
      for sub in range(5):
        lka_fb.update(mv_short, v_ego=v_ego, steering_angle_deg=0.0, steering_torque=0.0, model_updated=(sub == 0))
    self.assertLess(lka_fb._d_dot_left, -0.22)

  def test_sustained_yield_exit_far_cross_exit_and_no_torque_push_up(self):
    # 1. Opposing torque no longer boosts inward_accel_cap (EPS spring handles firmness naturally).
    def cap_at(opposing_trq: float):
      lka = LaneKeepController()
      for _ in range(40):
        lka.update(_model(left_y=-0.92, right_y=2.6), v_ego=20.0, steering_angle_deg=0.0, steering_torque=opposing_trq)
      return lka.inward_accel_cap

    self.assertAlmostEqual(cap_at(0.0), LKA_MAX_LAT_ACCEL, places=4)
    self.assertAlmostEqual(cap_at(150.0), LKA_MAX_LAT_ACCEL, places=4)

    # 2. Sustained outward push >= 165 CAN for 0.55s cleanly completes pillow-yield override.
    lka_y = LaneKeepController()
    for _ in range(10):
      lka_y.update(_model(left_y=-0.92, right_y=2.6), v_ego=20.0, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertTrue(lka_y.active)
    for _ in range(54):
      lka_y.update(_model(left_y=-0.92, right_y=2.6), v_ego=20.0, steering_angle_deg=0.0, steering_torque=170.0)
      self.assertTrue(lka_y.active)
    lka_y.update(_model(left_y=-0.92, right_y=2.6), v_ego=20.0, steering_angle_deg=0.0, steering_torque=170.0)
    self.assertFalse(lka_y.active)

    # 3. Far-cross exit (d_left < -0.55m -> left_y > -0.41m) releases cleanly after lane change without blinker.
    lka_far = LaneKeepController()
    for _ in range(10):
      lka_far.update(_model(left_y=-0.92, right_y=2.6), v_ego=20.0, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertTrue(lka_far.active)
    lka_far.update(_model(left_y=-0.35, right_y=3.25), v_ego=20.0, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertFalse(lka_far.active)

  def test_closing_speed_adaptive_onset_and_blindspot_escalation(self):
    # 1. Fast closing speed (-0.50 m/s) ramps curvature noticeably faster over first 0.15s than slow creep (-0.08 m/s).
    def ramp_after_150ms(closing_mps: float):
      lka = LaneKeepController()
      y = -1.10
      lka.update(_model(left_y=y, right_y=2.5), v_ego=20.0, steering_angle_deg=0.0, steering_torque=0.0, model_updated=True)
      for _ in range(6):
        y += closing_mps * 0.05
        for sub in range(5):
          lka.update(_model(left_y=y, right_y=2.5, left_slope=closing_mps / 20.0), v_ego=20.0, steering_angle_deg=0.0,
                     steering_torque=0.0, model_updated=(sub == 0))
      # Trigger deep inside margin and observe initial ramp over 15 ticks (0.15s)
      curvs = []
      for tick in range(15):
        lka.update(_model(left_y=-0.88, right_y=2.7, left_slope=closing_mps / 20.0), v_ego=20.0, steering_angle_deg=0.0,
                   steering_torque=0.0, model_updated=(tick % 5 == 0))
        curvs.append(lka.desired_curvature)
      return curvs[5]

    self.assertGreater(ramp_after_150ms(0.50), ramp_after_150ms(0.08) * 1.2)

    # 2. Blind-spot escalation: left_blindspot keeps left line active even with left_blinker=True,
    # lifts override ceiling 230 -> 275 CAN, and boosts strength to BSD_MAX_LAT_ACCEL.
    lka_bsd = LaneKeepController()
    for tick in range(60):
      lka_bsd.update(
        _model(left_y=-0.92, right_y=2.6),
        v_ego=20.0,
        steering_angle_deg=0.0,
        steering_torque=210.0,
        left_blinker=True,
        left_blindspot=True,
        model_updated=(tick % 5 == 0),
      )
    self.assertTrue(lka_bsd.active)
    self.assertTrue(lka_bsd.bsd_escalation_active)
    self.assertEqual(lka_bsd.left_line_state, 3)
    self.assertAlmostEqual(lka_bsd.inward_accel_cap, BSD_MAX_LAT_ACCEL, places=4)

    # Pushing past 275 CAN (285 CAN) cleanly overrides even with blind-spot protection active.
    for _ in range(8):
      lka_bsd.update(
        _model(left_y=-0.92, right_y=2.6),
        v_ego=20.0,
        steering_angle_deg=0.0,
        steering_torque=285.0,
        left_blinker=True,
        left_blindspot=True,
      )
    self.assertFalse(lka_bsd.active)

  def test_early_interior_margin_single_frame_glitch_high_std_and_pinch_suppressed(self):
    # 1. d = +0.05m (inside 0.02m trigger margin) stays quiet indefinitely.
    lka_mid = LaneKeepController()
    for tick in range(25):
      lka_mid.update(_model(left_y=-1.01, right_y=2.6), v_ego=18.0, steering_angle_deg=0.0,
                     steering_torque=0.0, model_updated=(tick % 5 == 0))
    self.assertFalse(lka_mid.active)

    # 2. Single 50ms vision glitch at d = +0.01m (< 0.02m, >= -0.02m) does not fire, while >= 0.06s confirms.
    lka_deb = LaneKeepController()
    for _ in range(5):
      lka_deb.update(_model(left_y=-0.97, right_y=2.6), v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertFalse(lka_deb.active)
    lka_deb.update(_model(left_y=-0.97, right_y=2.6), v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertTrue(lka_deb.active)

    # 3. High lane-line std (> 0.16m) stays suppressed even past the margin.
    lka_std = LaneKeepController()
    for _ in range(10):
      lka_std.update(_model(left_y=-0.92, right_y=2.6, left_std=0.22),
                     v_ego=18.0, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertFalse(lka_std.active)

    # 4. Hallucinated narrow pinch (< 2.45m width, 55s07-style 2.24m) suppresses triggers at d = +0.01m.
    lka_pinch = LaneKeepController()
    for _ in range(10):
      lka_pinch.update(_model(left_y=-0.97, right_y=1.27), v_ego=15.0, steering_angle_deg=0.0, steering_torque=0.0)
    self.assertFalse(lka_pinch.active)

  def test_straight_road_desired_curvature_never_triggers_curve_rail_or_anchor_snap(self):
    # 55s07 regression: straight lane lines with large E2E desiredCurvature produce zero geometric road_curvature.
    lka = LaneKeepController()
    lka.update(_model(left_y=-0.92, right_y=2.6, desired_curvature=0.0020, road_curvature=0.0),
               v_ego=15.0, steering_angle_deg=7.0, steering_torque=40.0, model_updated=True)
    self.assertAlmostEqual(lka.road_curvature, 0.0, places=9)
    self.assertTrue(lka.active)

    # Negative anchor_in (-0.00107) with straight lane lines produces zero upward rail snap.
    guided_straight, _ = compute_lka_guided_curvature(
      current_curvature=-0.00107,
      anchor_curvature=-0.00107,
      lka_desired_curvature=0.0004,
      d_dot=0.0,
      v_ego=15.0,
      nudge_right=True,
      road_curvature=lka.road_curvature,
      d_err=0.05,
    )
    self.assertAlmostEqual(guided_straight, -0.00107 + 0.0004, places=7)

    # Even on a real bend (road_curvature=+0.0006), tiny d_err=0.01 blends smoothly from anchor_in instead of snapping > 0.
    guided_bend, _ = compute_lka_guided_curvature(
      current_curvature=-0.00107,
      anchor_curvature=-0.00107,
      lka_desired_curvature=0.0002,
      d_dot=0.0,
      v_ego=15.0,
      nudge_right=True,
      road_curvature=0.0006,
      d_err=0.01,
    )
    self.assertLess(guided_bend, -0.0004)

  def test_inside_apex_active_curve_steering_suppressed_and_no_wrong_way_unwind_outside_line(self):
    # 54s11 regression: sharp right bend (poly road_curvature = +0.004) while actively steering right (-100 CAN)
    # suppresses non-BSD inside-apex right triggers, while occupied right_blindspot keeps protection active.
    lka = LaneKeepController()
    for tick in range(15):
      lka.update(_model(left_y=-2.6, right_y=0.80, desired_curvature=0.004),
                 v_ego=17.0, steering_angle_deg=-3.0, steering_torque=-100.0, model_updated=(tick % 5 == 0))
    self.assertFalse(lka.active)

    lka_bsd = LaneKeepController()
    for tick in range(10):
      lka_bsd.update(_model(left_y=-2.6, right_y=0.80, desired_curvature=0.004),
                     v_ego=17.0, steering_angle_deg=-3.0, steering_torque=-100.0,
                     right_blindspot=True, model_updated=(tick % 5 == 0))
    self.assertTrue(lka_bsd.active)

    # 53s30 regression: when driver actively turns further inward than LKA ever commanded
    # (current_curvature > lka_peak_curvature), compute_lka_guided_curvature never pulls back outward.
    cur_c = 0.0014
    guided, _ = compute_lka_guided_curvature(
      current_curvature=cur_c,
      anchor_curvature=0.0,
      lka_desired_curvature=0.0003,
      d_dot=0.02,
      v_ego=25.0,
      nudge_right=True,
      lka_peak_curvature=0.0012,
      d_err=0.06,
    )
    self.assertGreaterEqual(guided, cur_c)

    # Zero-ratchet: when wheel angle came from LKA itself (current_curvature <= lka_peak_curvature)
    # and d_dot >= 0 reduces desired_curvature to 0.0001, guided unwinds smoothly instead of holding cur_c.
    guided_unwind, _ = compute_lka_guided_curvature(
      current_curvature=0.0010,
      anchor_curvature=0.0,
      lka_desired_curvature=0.0001,
      d_dot=0.02,
      v_ego=25.0,
      nudge_right=True,
      lka_peak_curvature=0.0012,
      d_err=0.06,
    )
    self.assertAlmostEqual(guided_unwind, 0.0001, places=7)

  def test_low_speed_curvature_cap_and_18mph_closed_loop_line_ride(self):
    # At 18 mph (8.05 m/s), 1/v^2 delta-curvature cap keeps wheel deflection bounded instead of yanking hard.
    v_ego = 8.05
    v2 = v_ego * v_ego
    lka_cap = LaneKeepController()
    for tick in range(40):
      lka_cap.update(_model(left_y=-0.92, right_y=2.6), v_ego=v_ego, steering_angle_deg=0.0,
                     steering_torque=0.0, min_activation_speed_mph=15.0, model_updated=(tick % 5 == 0))
    self.assertTrue(lka_cap.active)
    self.assertLessEqual(lka_cap.inward_accel_cap, LKA_MAX_DELTA_CURV * v2 + 1e-6)
    self.assertLessEqual(abs(lka_cap.desired_curvature), LKA_MAX_DELTA_CURV + 1e-6)

    # Closed-loop 18 mph hands-off line ride still arrests drift smoothly (drops == 0) and reaches 5s/10s/15s escalation.
    lka = LaneKeepController()
    left_y = -0.99
    curv = 0.0
    anchor = 0.0
    peak = 0.0
    was_active = False
    lat_vel_out = 0.15
    crown_accel_out = 0.06
    min_d_left = 99.0
    off_ticks = 0
    alerts_seen = set()

    for tick in range(1600):
      left_y += lat_vel_out * DT_CTRL
      lat_vel_out += (crown_accel_out - curv * v2) * DT_CTRL
      lka.update(_model(left_y=left_y, right_y=left_y + 3.6,
                        left_slope=lat_vel_out / v_ego, right_slope=lat_vel_out / v_ego),
                 v_ego=v_ego, steering_angle_deg=0.0,
                 steering_torque=0.0, min_activation_speed_mph=15.0, model_updated=(tick % 5 == 0))
      alerts_seen.add(lka.alert)
      d_left = -left_y - (lka.w_half + lka.camera_offset)
      min_d_left = min(min_d_left, d_left)
      if lka.active:
        if not was_active:
          anchor = curv
          peak = curv
        guided, anchor = compute_lka_guided_curvature(
          current_curvature=curv,
          anchor_curvature=anchor,
          lka_desired_curvature=lka.desired_curvature,
          d_dot=lka._d_dot_left,
          v_ego=v_ego,
          nudge_right=True,
          max_inward_accel=lka.inward_accel_cap,
          lka_peak_curvature=peak,
          road_curvature=lka.road_curvature,
          d_err=lka.active_d_err,
        )
        peak = max(peak, guided)
        target_curv = max(anchor, guided)
      else:
        if tick > 25 and lka.alert != LaneKeepAlert.EMERGENCY_DEPARTURE:
          off_ticks += 1
        target_curv = 0.0
      was_active = lka.active
      curv += (DT_CTRL / (0.10 + DT_CTRL)) * (target_curv - curv)
      if lka.alert == LaneKeepAlert.EMERGENCY_DEPARTURE:
        break

    self.assertGreater(min_d_left, -0.35)
    self.assertEqual(off_ticks, 0)
    self.assertIn(LaneKeepAlert.KEEP_HANDS_ON_WHEEL, alerts_seen)
    self.assertIn(LaneKeepAlert.KEEP_HANDS_ON_WHEEL_CHIME, alerts_seen)
    self.assertIn(LaneKeepAlert.EMERGENCY_DEPARTURE, alerts_seen)

  def test_hands_off_phase2_straightening_prevents_cross_lane_pingpong(self):
    # Closed-loop 42 & 55 mph departure tests verifying Phase-2 straightening settles parallel inside the lane
    # without crossing the opposite line (1.2m), never flips sides, and never ratchets anchor outward.
    for v_mph, init_dd_out in ((42.0, 0.25), (55.0, 0.25), (55.0, 0.35)):
      v_ego = v_mph * 0.44704
      v2 = v_ego * v_ego
      lka = LaneKeepController()
      left_y = -1.01
      lat_vel_out = init_dd_out
      curv = 0.0
      saw_straightening = False
      max_str_curv = 0.0
      anchor_at_str_entry = None
      released_d_dot = None
      released_once = False

      for tick in range(1000):
        left_y += lat_vel_out * DT_CTRL
        lat_vel_out -= curv * v2 * DT_CTRL
        lka.update(
          _model(left_y=left_y, right_y=left_y + 3.6,
                 left_slope=lat_vel_out / v_ego, right_slope=lat_vel_out / v_ego),
          v_ego=v_ego,
          steering_angle_deg=0.0,
          steering_torque=0.0,
          model_updated=(tick % 5 == 0),
          current_curvature=curv,
        )
        if lka.straightening:
          if not saw_straightening:
            anchor_at_str_entry = lka._entry_curvature
          saw_straightening = True
          max_str_curv = max(max_str_curv, lka.straighten_curvature)
          self.assertFalse(lka.nudge_active)
          self.assertEqual(lka.left_line_state, 3)
          self.assertEqual(lka.right_line_state, 1)
          self.assertAlmostEqual(lka._entry_curvature, anchor_at_str_entry, places=9)
        if lka.active:
          target_curv = lka.guided_curvature
        else:
          if saw_straightening and not released_once:
            released_once = True
            released_d_dot = -lat_vel_out
          target_curv = 0.0
        curv += (DT_CTRL / (0.10 + DT_CTRL)) * (target_curv - curv)

      final_d = -left_y - (lka.w_half + lka.camera_offset)
      self.assertTrue(saw_straightening, f"Phase 2 never entered at {v_mph} mph / {init_dd_out} m/s")
      self.assertGreater(max_str_curv, 0.0, f"Phase 2 never applied counter-steer at {v_mph} mph / {init_dd_out} m/s")
      self.assertTrue(released_once, f"Phase 2 never released at {v_mph} mph / {init_dd_out} m/s")
      self.assertLessEqual(released_d_dot, 0.08, f"Released too fast at {v_mph} mph: {released_d_dot}")
      self.assertLess(final_d, 0.55, f"Ping-ponged across lane at {v_mph} mph: final_d={final_d}")

    # Any driver touch (+60 or -60 CAN) during Phase 2 releases immediately.
    for touch_trq in (60.0, -60.0):
      lka_t = LaneKeepController()
      v_ego = 24.6
      y = -0.92
      for tick in range(25):
        lka_t.update(_model(left_y=y, right_y=y + 3.6, left_slope=0.10 / v_ego, right_slope=0.10 / v_ego),
                     v_ego=v_ego, steering_angle_deg=0.0, steering_torque=0.0,
                     model_updated=(tick % 5 == 0), current_curvature=0.0)
      self.assertTrue(lka_t.active)
      # Move back near line with sustained inward velocity (>= 0.08s debounce) to enter Phase 2.
      for step in range(6):
        y -= 0.015
        for sub in range(5):
          lka_t.update(_model(left_y=y, right_y=y + 3.6, left_slope=-0.30 / v_ego, right_slope=-0.30 / v_ego),
                       v_ego=v_ego, steering_angle_deg=0.0, steering_torque=0.0,
                       model_updated=(sub == 0), current_curvature=0.0002)
      self.assertTrue(lka_t.straightening)
      lka_t.update(_model(left_y=y, right_y=y + 3.6, left_slope=-0.30 / v_ego, right_slope=-0.30 / v_ego),
                   v_ego=v_ego, steering_angle_deg=0.0, steering_torque=touch_trq,
                   model_updated=False, current_curvature=0.0)
      self.assertFalse(lka_t.straightening)
      self.assertFalse(lka_t.active)

  def test_early_ttc_steep_approach_authority_and_over_line_return_before_straightening(self):
    v_ego = 25.9  # ~58 mph

    # 1. At d = +0.18m (left_y = -1.14), parallel driving stays completely silent while -0.40 m/s triggers quickly via TTC.
    lka_par = LaneKeepController()
    for tick in range(40):
      lka_par.update(_model(left_y=-1.14, right_y=2.46, left_slope=0.0, right_slope=0.0),
                     v_ego=v_ego, steering_angle_deg=0.0, steering_torque=0.0, model_updated=(tick % 5 == 0))
    self.assertFalse(lka_par.active)

    lka_ttc = LaneKeepController()
    # Warm up parallel briefly so complementary filter has clean zero bias, then angle toward left line at -0.40 m/s.
    for tick in range(10):
      lka_ttc.update(_model(left_y=-1.14, right_y=2.46, left_slope=0.0, right_slope=0.0),
                     v_ego=v_ego, steering_angle_deg=0.0, steering_torque=0.0, model_updated=(tick % 5 == 0))
    triggered = False
    for tick in range(16):
      lka_ttc.update(_model(left_y=-1.14, right_y=2.46, left_slope=0.40 / v_ego, right_slope=0.40 / v_ego),
                     v_ego=v_ego, steering_angle_deg=0.0, steering_torque=0.0, model_updated=(tick % 5 == 0))
      if lka_ttc.active:
        triggered = True
        break
    self.assertTrue(triggered)
    self.assertGreater(lka_ttc.inward_accel_cap, LKA_MAX_LAT_ACCEL)

    # 2. Gentle drift (-0.15 m/s) keeps soft LKA_MAX_LAT_ACCEL (0.22 m/s^2); steep -0.60 m/s lifts to LKA_STEEP_MAX_LAT_ACCEL (0.50 m/s^2).
    def cap_for_closing(closing_mps: float):
      lka_c = LaneKeepController()
      for tick in range(10):
        lka_c.update(_model(left_y=-0.94, right_y=2.66, left_slope=0.0, right_slope=0.0),
                     v_ego=v_ego, steering_angle_deg=0.0, steering_torque=0.0, model_updated=(tick % 5 == 0))
      for tick in range(25):
        y = -0.94 + closing_mps * (tick + 1) * DT_CTRL
        lka_c.update(_model(left_y=y, right_y=y + 3.6, left_slope=closing_mps / v_ego, right_slope=closing_mps / v_ego),
                     v_ego=v_ego, steering_angle_deg=0.0, steering_torque=0.0, model_updated=(tick % 5 == 0))
      return lka_c.inward_accel_cap

    self.assertAlmostEqual(cap_for_closing(0.15), LKA_MAX_LAT_ACCEL, places=4)
    self.assertGreater(cap_for_closing(0.60), LKA_STEEP_MAX_LAT_ACCEL - 0.05)

    # 3. Already over the line (d = -0.30m -> left_y = -0.66): Phase 2 must stay off while d < -0.02m,
    #    calmly return across the paint first, then straighten inside the lane without ping-ponging.
    lka_ov = LaneKeepController()
    v2 = v_ego * v_ego
    left_y = -0.66
    lat_vel_out = 0.0
    curv = 0.0
    saw_str = False
    for tick in range(900):
      left_y += lat_vel_out * DT_CTRL
      lat_vel_out -= curv * v2 * DT_CTRL
      d_left = -left_y - (lka_ov.w_half + lka_ov.camera_offset)
      lka_ov.update(
        _model(left_y=left_y, right_y=left_y + 3.6,
               left_slope=lat_vel_out / v_ego, right_slope=lat_vel_out / v_ego),
        v_ego=v_ego, steering_angle_deg=0.0, steering_torque=0.0,
        model_updated=(tick % 5 == 0), current_curvature=curv,
      )
      if lka_ov.straightening:
        saw_str = True
        self.assertGreaterEqual(d_left, LKA_STRAIGHTEN_MIN_D_M - 0.01,
                                f"Phase 2 counter-steered on shoulder at d={d_left:.3f}m")
      target_curv = lka_ov.guided_curvature if lka_ov.active else 0.0
      curv += (DT_CTRL / (0.10 + DT_CTRL)) * (target_curv - curv)
    final_d = -left_y - (lka_ov.w_half + lka_ov.camera_offset)
    self.assertTrue(saw_str)
    self.assertGreater(final_d, 0.0)
    self.assertLess(final_d, 0.55)

  def test_hands_off_right_line_riding_relaxes_anchor_and_returns_across_line(self):
    v_ego = 23.7  # ~53 mph
    v2 = v_ego * v_ego
    # 1. Steady over-line return headroom engages below d = -0.08m even with d_dot ~ 0.
    lka_cap = LaneKeepController()
    for tick in range(40):
      lka_cap.update(_model(left_y=-2.80, right_y=0.68, left_slope=0.0, right_slope=0.0),
                     v_ego=v_ego, steering_angle_deg=0.0, steering_torque=0.0,
                     model_updated=(tick % 5 == 0), current_curvature=0.0)
    self.assertTrue(lka_cap.active)
    self.assertGreater(lka_cap.inward_accel_cap, LKA_MAX_LAT_ACCEL + 0.05)

    # 2. Hands-off right-line drift entered while steered slightly right (+0.0003 outward curvature):
    #    entry anchor must not ratchet further outward and must relax smoothly toward 0.0,
    #    returning the tire near/inside the painted line without cross-lane ping-pong.
    lka = LaneKeepController()
    right_y = 0.93  # dR = +0.05m
    curv = 0.0003   # steered slightly right (outward toward right line)
    lat_vel_out = 0.20  # m/s drifting right
    anchor_history = []
    min_d = 9.9
    max_d = -9.9
    for tick in range(900):
      right_y -= lat_vel_out * DT_CTRL
      lat_vel_out += curv * v2 * DT_CTRL
      d_right = right_y - (lka.w_half - lka.camera_offset)
      lka.update(
        _model(left_y=right_y - 3.6, right_y=right_y,
               left_slope=-lat_vel_out / v_ego, right_slope=-lat_vel_out / v_ego),
        v_ego=v_ego, steering_angle_deg=0.0, steering_torque=0.0,
        model_updated=(tick % 5 == 0), current_curvature=curv,
      )
      if lka.active:
        anchor_history.append(lka._entry_curvature)
        min_d = min(min_d, d_right)
        max_d = max(max_d, d_right)
      target_curv = lka.guided_curvature if lka.active else 0.0
      curv += (DT_CTRL / (0.10 + DT_CTRL)) * (target_curv - curv)
    final_d = right_y - (lka.w_half - lka.camera_offset)
    self.assertTrue(anchor_history)
    # Never ratchets further outward past entry curvature + tiny float tolerance.
    self.assertLessEqual(max(anchor_history), 0.00031)
    # Relaxes significantly toward straight ahead (0.0).
    self.assertLess(min(anchor_history), 0.00015)
    # Returns cleanly back to near/inside the painted line without cross-lane ping-pong.
    self.assertGreaterEqual(final_d, -0.05)
    self.assertLess(max_d, 0.75)


if __name__ == "__main__":
  unittest.main()
