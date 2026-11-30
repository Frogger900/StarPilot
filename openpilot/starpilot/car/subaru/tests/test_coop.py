from dataclasses import replace
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import Mock

from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.subaru.coop_steering import prepare, selected
from opendbc.car.subaru.interface import CarInterface
from opendbc.car.subaru.values import CAR, FROGGER_ANGLE_SIBLINGS, SubaruFlags
from opendbc.car.vehicle_model import VehicleModel
from openpilot.cereal import log, messaging
from openpilot.common.params import Params
from openpilot.selfdrive.controls.lib.latcontrol_angle import LatControlAngle
from openpilot.selfdrive.selfdrived.alertmanager import AlertManager
from openpilot.selfdrive.selfdrived.events import ET, Events
from openpilot.selfdrive.selfdrived.selfdrived import SelfdriveD
from openpilot.starpilot.aol.intent import AolSettings
from openpilot.starpilot.aol.runtime import AxisDecision
from openpilot.starpilot.controllers.mode_actions import SwitchbackCooldown
from openpilot.starpilot.ui.feature_settings_owner import FeatureSettingsOwner
from openpilot.starpilot.ui.feature_settings_state import row_change
from openpilot.starpilot.ui.vehicle_bool import VEHICLE_BOOL_KEYS, confirmation_question
from openpilot.starpilot.vehicle_preferences import VehicleStartupPreferences


ELIGIBLE_CARS = FROGGER_ANGLE_SIBLINGS | {CAR.SUBARU_LEGACY_2025}
INELIGIBLE_CARS = (CAR.SUBARU_OUTBACK_2023, CAR.SUBARU_ASCENT_2023, CAR.SUBARU_FORESTER_2022)


def test_coop_vehicle_settings_visibility_and_confirmation_and_authority(tmp_path):
  params = Params(str(tmp_path))
  assert 'SubaruCoopSteering' in VEHICLE_BOOL_KEYS

  for car in INELIGIBLE_CARS:
    cp = CarInterface.get_params(car, gen_empty_fingerprint(), [], False, False, False)
    owner = FeatureSettingsOwner(params, lambda group: True, vehicle_fingerprint=lambda cp=cp: cp.carFingerprint,
                                 vehicle_params=lambda cp=cp: cp, configuration_vehicle=lambda: True)
    keys = {row.key for row in owner.snapshot('vehicle', parked=True, system_long=False, lateral_context=True, metric=True).rows}
    assert 'SubaruCoopSteering' not in keys

  for car in sorted(ELIGIBLE_CARS):
    sub_params = Params(str(tmp_path / car))
    sub_params.put_bool('IsReleaseBranch', True, block=True)
    cp = CarInterface.get_params(car, gen_empty_fingerprint(), [], False, False, False)
    permitted = [True]
    owner = FeatureSettingsOwner(sub_params, lambda group: permitted[0], vehicle_fingerprint=lambda cp=cp: cp.carFingerprint,
                                 vehicle_params=lambda cp=cp: cp, configuration_vehicle=lambda: True)

    # Not editable while driving.
    driving_row = next(row for row in owner.snapshot('vehicle', parked=False, system_long=False, lateral_context=True, metric=True).rows
                       if row.key == 'SubaruCoopSteering')
    assert not driving_row.available

    # Editable in Park even on release branches.
    row = next(row for row in owner.snapshot('vehicle', parked=True, system_long=False, lateral_context=True, metric=True).rows
               if row.key == 'SubaruCoopSteering')
    assert row.available and row.value == 'Off' and row.label == 'Subaru Co-op Steering'

    request = row_change(row)
    assert request is not None
    assert 'cooperative steering' in confirmation_question(request).lower()
    assert not owner.apply(request)  # Requires confirmation.
    permitted[0] = False
    assert not owner.apply(replace(request, confirmation=True))
    permitted[0] = True
    assert owner.apply(replace(request, confirmation=True))
    assert sub_params.get_bool('SubaruCoopSteering')
    assert not owner.apply(replace(request, confirmation=True))  # Duplicate exact commit rejected.


def test_startup_preferences_read_prepare_and_finalize_respect_gates(tmp_path):
  params = Params(str(tmp_path))
  for raw, safe, expected in ((None, b'0', False), (b'0', b'0', False), (b'1', b'0', True),
                              (b'true', b'0', False), (b'1', b'1', False), (b'1', b'invalid', False)):
    if raw is None:
      params.remove('SubaruCoopSteering')
    else:
      Path(params.get_param_path('SubaruCoopSteering')).write_bytes(raw)
    Path(params.get_param_path('SafeMode')).write_bytes(safe)

    # Works even when IsReleaseBranch is 1.
    Path(params.get_param_path('IsReleaseBranch')).write_bytes(b'1')
    choice = VehicleStartupPreferences.read(params, enabled=True)
    assert choice.subaru_coop_steering == expected
    assert not VehicleStartupPreferences.read(params, enabled=False).subaru_coop_steering

    baseline = replace(choice, subaru_coop_steering=False)
    for car in CAR:
      cp = CarInterface.get_params(car, gen_empty_fingerprint(), [], True, False, False)
      baseline_cp = CarInterface.get_params(car, gen_empty_fingerprint(), [], True, False, False)
      before = baseline.prepare(baseline_cp).to_dict()
      choice.prepare(cp)
      assert selected(cp) == (expected and car in ELIGIBLE_CARS)
      if car not in ELIGIBLE_CARS or not expected:
        assert cp.to_dict() == before

  # finalize() must clear COOP_STEERING if a cached CP had it set when preference is Off.
  cp = CarInterface.get_params(CAR.SUBARU_LEGACY_2025, gen_empty_fingerprint(), [], False, False, False)
  prepare(cp, True)
  assert bool(cp.flags & SubaruFlags.COOP_STEERING)
  off_prefs = VehicleStartupPreferences(subaru_coop_steering=False)
  off_prefs.finalize(cp)
  assert not (cp.flags & SubaruFlags.COOP_STEERING)


def test_latcontrol_angle_coop_saturation_grace():
  dt = 0.01
  vm = VehicleModel(CarInterface.get_params(CAR.SUBARU_LEGACY_2025, gen_empty_fingerprint(), [], False, False, False).as_reader())
  vparams = log.VehicleParameters.new_message()

  cp_coop = CarInterface.get_params(CAR.SUBARU_LEGACY_2025, gen_empty_fingerprint(), [], False, False, False)
  prepare(cp_coop, True)
  ctrl_coop = LatControlAngle(cp_coop.as_reader(), None, dt)

  cp_off = CarInterface.get_params(CAR.SUBARU_LEGACY_2025, gen_empty_fingerprint(), [], False, False, False)
  ctrl_off = LatControlAngle(cp_off.as_reader(), None, dt)

  # Sub-80 CAN co-op nudge (65 CAN -> steeringPressed=False) held for 1.5s:
  # Off triggers saturation (~1.0s steerLimitTimer), Co-op suppresses it cleanly!
  cs = structs.CarState.new_message()
  cs.vEgo = 20.0
  cs.steeringPressed = False
  cs.steeringAngleDeg = 10.0
  cs.steeringTorque = 65.0  # > COOP_TORQUE_DEADZONE (55), < STEER_THRESHOLD (80)
  sat_coop = []
  sat_off = []
  for _ in range(150):
    _, _, log_coop = ctrl_coop.update(True, cs, vm, vparams, False, 0.0, False, 0.2)
    _, _, log_off = ctrl_off.update(True, cs, vm, vparams, False, 0.0, False, 0.2)
    sat_coop.append(log_coop.saturated)
    sat_off.append(log_off.saturated)
  assert not any(sat_coop)
  assert any(sat_off)

  # Once hands-off (>1.2s grace + >1.0s steerLimitTimer) with genuine persistent >2.5 deg error, saturation still triggers.
  cs.steeringTorque = 0.0
  triggered = False
  for _ in range(250):
    _, _, log_coop = ctrl_coop.update(True, cs, vm, vparams, False, 0.0, False, 0.2)
    triggered |= log_coop.saturated
  assert triggered


def test_selfdrived_retires_held_steer_saturated_warning_under_coop():
  now = time.monotonic_ns()
  names = ('deviceState', 'carControl', 'longitudinalPlan', 'starpilotLongitudinalPlan', 'modelV2', 'slcState')
  data = {name: getattr(messaging.new_message(name), name) for name in names}
  data['carControl'].hudControl.visualAlert = structs.CarControl.HUDControl.VisualAlert.none
  data['carControl'].hudControl.audibleAlert = structs.CarControl.HUDControl.AudibleAlert.none

  class _Sm:
    def __init__(self):
      self.frame = 1
      self.seen = dict.fromkeys(names, True)
      self.valid = dict.fromkeys(names, True)
      self.alive = dict.fromkeys(names, True)
      self.logMonoTime = dict.fromkeys(names, now)
      self.recv_time = dict.fromkeys(names, now / 1e9)

    def __getitem__(self, key):
      return data[key]

  cp = CarInterface.get_params(CAR.SUBARU_LEGACY_2025, gen_empty_fingerprint(), [], False, False, False)
  cp.alternativeExperience = 32
  prepare(cp, True)

  drive = SelfdriveD.__new__(SelfdriveD)
  drive.CP = cp.as_reader()
  drive.enabled = True
  drive.personality = log.LongitudinalPersonality.standard
  drive.is_metric = False
  drive.events = Events()
  drive.AM = AlertManager()
  drive.params = Mock(spec=Params, get=lambda _k: None)
  drive.switchback_capable = False
  drive.switchback_setting_ns = now
  drive.switchback_cooldown_ns = 0
  drive.switchback_cooldown = SwitchbackCooldown()
  drive.aol_axis_decision = AxisDecision()
  drive.aol_fault_reason = 'none'
  drive.radar_recovery_enabled = False
  drive.legacy_2025_green_wheel_active = False
  drive.subaru_unlatched_drive_ticks = 0
  drive.aol_settings = AolSettings(True, 0., 0, 0, (0, 0, 0), (0, 0, 0), lka_enabled=False)
  drive.aol_last_intent = SimpleNamespace(settingsQualified=True, allowedLatch=True, lateralArmed=True)
  vars(drive)['state_machine'] = SimpleNamespace(current_alert_types=[], soft_disable_timer=0)
  vars(drive)['sm'] = _Sm()

  events = Events()
  events.add(log.OnroadEvent.EventName.steerSaturated)
  drive.AM.add_many(0, events.create_alerts([ET.WARNING]))
  drive.AM.process_alerts(0, set())
  assert drive.AM.current_alert.alert_type == 'steerSaturated/warning'

  cs = structs.CarState.new_message()
  cs.vEgo = 20.0
  cs.vEgoRaw = 20.0
  cs.canValid = True
  cs.cruiseState.available = True
  cs.gearShifter = structs.CarState.GearShifter.drive
  cs.steeringPressed = True
  cs.steeringTorque = 120.0
  drive.sm.frame += 1
  drive.update_alerts(cs)
  assert 'steerSaturated/warning' not in drive.AM.alerts
  assert drive.AM.current_alert.alert_type != 'steerSaturated/warning'
