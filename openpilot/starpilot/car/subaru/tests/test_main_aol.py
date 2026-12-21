"""A fresh physical MAIN waits for its own current fault observation."""
from types import SimpleNamespace

from opendbc.car import structs
from openpilot.starpilot.aol.intent import AolSettings
from openpilot.starpilot.aol.runtime import AxisDecision
from openpilot.starpilot.car.subaru.aol import SubaruStockCardIntent


def state():
  cs = structs.CarState(canValid=True, gearShifter=structs.CarState.GearShifter.drive)
  cs.cruiseState.available = False
  return cs


def observe(owner, cs, now, event, fault):
  sm = SimpleNamespace(logMonoTime={'onroadEvents': event}, valid={'onroadEvents': True})
  owner.observe_startup_readiness(sm, cs, now_ns=now)
  owner.update(cs, now_ns=now, fault_active=fault)


def owner():
  return SubaruStockCardIntent(AolSettings(True, 0., 0, 0, (0, 0, 0), (0, 0, 0)), main_arm=True)


def test_main_waits_for_post_edge_observation_and_allows_stopped_intent():
  intent, cs = owner(), state()
  cs.standstill = cs.brakePressed = True
  observe(intent, cs, 1_000_000, 1_000_000, True)
  cs.cruiseState.available = True
  observe(intent, cs, 10_000_000, 1_000_000, True)
  assert not intent.allowed_latch
  observe(intent, cs, 20_000_000, 10_000_000, False)
  assert intent.allowed_latch
  assert not cs.cruiseState.enabled


def test_new_post_main_fault_consumes_gesture_without_rearming_when_it_clears():
  intent, cs = owner(), state()
  observe(intent, cs, 1_000_000, 1_000_000, False)
  cs.cruiseState.available = True
  observe(intent, cs, 10_000_000, 1_000_000, False)
  observe(intent, cs, 20_000_000, 10_000_000, True)
  observe(intent, cs, 30_000_000, 20_000_000, False)
  assert not intent.allowed_latch


def test_expired_main_edge_and_startup_held_main_cannot_arm():
  intent, cs = owner(), state()
  cs.cruiseState.available = True
  observe(intent, cs, 1_000_000, 1_000_000, False)
  assert not intent.allowed_latch
  cs.cruiseState.available = False
  observe(intent, cs, 2_000_000, 2_000_000, False)
  cs.cruiseState.available = True
  observe(intent, cs, 10_000_000, 2_000_000, False)
  observe(intent, cs, 211_000_000, 2_000_000, False)
  observe(intent, cs, 220_000_000, 220_000_000, False)
  assert not intent.allowed_latch


def test_physical_acc_fault_cancels_pending_main_edge():
  intent, cs = owner(), state()
  observe(intent, cs, 1_000_000, 1_000_000, False)
  cs.cruiseState.available = True
  observe(intent, cs, 10_000_000, 1_000_000, False)
  cs.accFaulted = True
  observe(intent, cs, 20_000_000, 10_000_000, False)
  cs.accFaulted = False
  observe(intent, cs, 30_000_000, 20_000_000, False)
  assert not intent.allowed_latch


def test_impreza_main_setting_is_exact_and_preserves_stock_assist_selection():
  from opendbc.car.subaru.interface import CarInterface
  from opendbc.car.subaru.values import CAR
  from opendbc.car.subaru.stock_aol import IMPREZA_MAIN_AOL, qualified
  from opendbc.car.subaru import software_cruise, sng
  from openpilot.starpilot.car.subaru.aol import policy_for, create_intent

  for word in (0, 8, 512, 520):
    cp = CarInterface.get_non_essential_params(CAR.SUBARU_IMPREZA_2020)
    cp.safetyConfigs[0].safetyParam = word
    policy = policy_for(cp)
    assert policy.intent_supported and policy.safety_param_addition == IMPREZA_MAIN_AOL
    assert create_intent(cp, owner().settings).main_arm
    cp.alternativeExperience = 32
    cp.safetyConfigs[0].safetyParam |= policy.safety_param_addition
    assert qualified(cp, marked_only=True)
    assert create_intent(cp, owner().settings).main_arm
    assert software_cruise.eligible(cp) and sng.eligible(cp)
    cp.alternativeExperience = 0
    assert not qualified(cp) and not software_cruise.eligible(cp) and not sng.eligible(cp)
    cp.alternativeExperience = 32
    cp.safetyConfigs[0].safetyParam |= 2
    assert not qualified(cp)
  cp = CarInterface.get_non_essential_params(CAR.SUBARU_FORESTER)
  cp.alternativeExperience = 32
  cp.safetyConfigs[0].safetyParam |= IMPREZA_MAIN_AOL
  assert not qualified(cp) and not sng.eligible(cp)


def test_outback_main_intent_uses_only_existing_exact_native_profiles():
  from opendbc.car.subaru.interface import CarInterface
  from opendbc.car.subaru.values import CAR, FROGGER_ANGLE_SIBLINGS, SubaruFlags
  from opendbc.car.subaru.stock_aol import qualified
  from openpilot.starpilot.car.subaru.aol import create_intent

  for stopped_start in (False, True):
    cp = CarInterface.get_non_essential_params(CAR.SUBARU_OUTBACK_2023)
    if stopped_start:
      cp.flags = int(cp.flags) | int(SubaruFlags.STOP_START_OFF)
      cp.safetyConfigs[0].safetyParam |= 256
    assert qualified(cp)
    assert create_intent(cp, owner().settings).main_arm
    cp.alternativeExperience = 32
    assert qualified(cp, marked_only=True)
    cp.safetyConfigs[0].safetyParam |= 2
    assert not qualified(cp) and not create_intent(cp, owner().settings).main_arm
  for candidate in sorted(FROGGER_ANGLE_SIBLINGS | {CAR.SUBARU_LEGACY_2025}):
    legacy = CarInterface.get_non_essential_params(candidate)
    legacy.alternativeExperience = 32
    legacy_intent = create_intent(legacy, owner().settings)
    assert qualified(legacy) and legacy_intent.main_arm and legacy_intent.allow_manumatic
    legacy_cs = state()
    legacy_cs.gearShifter = structs.CarState.GearShifter.manumatic
    observe(legacy_intent, legacy_cs, 1_000_000, 1_000_000, False)
    legacy_cs.cruiseState.available = True
    observe(legacy_intent, legacy_cs, 10_000_000, 1_000_000, False)
    observe(legacy_intent, legacy_cs, 20_000_000, 10_000_000, False)
    assert legacy_intent.allowed_latch

    # Pressing MAIN while still in Park, passing through Reverse, then shifting to Drive arms AOL.
    park_intent = create_intent(legacy, owner().settings)
    park_cs = state()
    park_cs.gearShifter = structs.CarState.GearShifter.park
    observe(park_intent, park_cs, 1_000_000, 1_000_000, False)
    park_cs.cruiseState.available = True
    observe(park_intent, park_cs, 10_000_000, 1_000_000, False)
    assert not park_intent.allowed_latch
    park_cs.gearShifter = structs.CarState.GearShifter.reverse
    observe(park_intent, park_cs, 20_000_000, 10_000_000, False)
    assert not park_intent.allowed_latch
    park_cs.gearShifter = structs.CarState.GearShifter.drive
    observe(park_intent, park_cs, 30_000_000, 20_000_000, False)
    observe(park_intent, park_cs, 40_000_000, 30_000_000, False)
    assert park_intent.allowed_latch

  outback = CarInterface.get_non_essential_params(CAR.SUBARU_OUTBACK)
  outback.alternativeExperience = 32
  assert qualified(outback) and not create_intent(outback, owner().settings).main_arm


def test_legacy_2025_manumatic_and_lka_intent():
  from opendbc.car.subaru.interface import CarInterface
  from opendbc.car.subaru.stock_aol import qualified
  from opendbc.car.subaru.values import CAR, FROGGER_ANGLE_SIBLINGS
  from openpilot.starpilot.aol.intent import independent_axis_requested
  from openpilot.starpilot.car.events import unsupported_gear
  from openpilot.starpilot.car.subaru.aol import create_intent

  Gear = structs.CarState.GearShifter
  ButtonEvent = structs.CarState.ButtonEvent
  ButtonType = ButtonEvent.Type

  assert Gear.manumatic in CarInterface.DRIVABLE_GEARS

  outback_2023 = CarInterface.get_non_essential_params(CAR.SUBARU_OUTBACK_2023)
  ascent_2023 = CarInterface.get_non_essential_params(CAR.SUBARU_ASCENT_2023)
  assert unsupported_gear(outback_2023, Gear.manumatic)
  assert unsupported_gear(ascent_2023, Gear.manumatic)

  aol_settings = AolSettings(True, 0., 0, 0, (0, 0, 0), (0, 0, 0))
  lka_only_settings = AolSettings(False, 0., 0, 0, (0, 0, 0), (0, 0, 0), lka_enabled=True)
  disabled_settings = AolSettings(False, 0., 0, 0, (0, 0, 0), (0, 0, 0), lka_enabled=False)
  assert independent_axis_requested(aol_settings)
  assert independent_axis_requested(lka_only_settings)
  assert not independent_axis_requested(disabled_settings)

  legacy_lka_only = CarInterface.get_non_essential_params(CAR.SUBARU_LEGACY_2025)
  legacy_lka_only.alternativeExperience = 32
  legacy_lka_intent = create_intent(legacy_lka_only, lka_only_settings)
  assert qualified(legacy_lka_only) and legacy_lka_intent.main_arm and legacy_lka_intent.allow_manumatic

  for candidate in sorted(FROGGER_ANGLE_SIBLINGS | {CAR.SUBARU_LEGACY_2025}):
    legacy = CarInterface.get_non_essential_params(candidate)
    legacy.alternativeExperience = 32
    assert not unsupported_gear(legacy, Gear.manumatic)
    legacy_intent = create_intent(legacy, aol_settings)
    assert qualified(legacy) and legacy_intent.main_arm and legacy_intent.allow_manumatic

    legacy_cs = state()
    legacy_cs.gearShifter = Gear.drive
    observe(legacy_intent, legacy_cs, 1_000_000, 1_000_000, False)
    legacy_cs.cruiseState.available = True
    observe(legacy_intent, legacy_cs, 10_000_000, 1_000_000, False)
    observe(legacy_intent, legacy_cs, 20_000_000, 10_000_000, False)
    assert legacy_intent.allowed_latch

    legacy_cs.gearShifter = Gear.manumatic
    legacy_cs.buttonEvents = [
      ButtonEvent.new_message(type=ButtonType.lkas, pressed=True),
      ButtonEvent.new_message(type=ButtonType.lkas, pressed=False),
    ]
    observe(legacy_intent, legacy_cs, 30_000_000, 20_000_000, False)
    assert legacy_intent.allowed_latch

    legacy_cs.buttonEvents = []
    observe(legacy_intent, legacy_cs, 40_000_000, 30_000_000, False)
    assert legacy_intent.allowed_latch


def test_legacy_2025_passive_dashcam_silences_chimes_and_lka_hands_warn():
  import time
  from unittest.mock import Mock
  from openpilot.cereal import log, messaging
  from openpilot.common.params import Params
  from openpilot.selfdrive.selfdrived.alertmanager import AlertManager
  from openpilot.selfdrive.selfdrived.events import Events
  from openpilot.selfdrive.selfdrived.selfdrived import SelfdriveD
  from openpilot.starpilot.controllers.mode_actions import SwitchbackCooldown

  now = time.monotonic_ns()
  names = ('deviceState', 'carControl', 'longitudinalPlan', 'starpilotLongitudinalPlan', 'modelV2', 'slcState')
  data = {name: getattr(messaging.new_message(name), name) for name in names}
  data['carControl'].hudControl.lanesVisible = False
  data['carControl'].hudControl.visualAlert = structs.CarControl.HUDControl.VisualAlert.steerRequired
  data['carControl'].hudControl.audibleAlert = structs.CarControl.HUDControl.AudibleAlert.warningSoft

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

  drive = SelfdriveD.__new__(SelfdriveD)
  drive.enabled = False
  drive.personality = log.LongitudinalPersonality.standard
  drive.is_metric = False
  drive.events = Events()
  drive.params = Mock(spec=Params, get=lambda _k: None)
  drive.switchback_capable = False
  drive.switchback_setting_ns = now
  drive.switchback_cooldown_ns = 0
  drive.switchback_cooldown = SwitchbackCooldown()
  drive.aol_axis_decision = AxisDecision()
  drive.aol_fault_reason = 'none'
  drive.radar_recovery_enabled = False
  vars(drive)['state_machine'] = SimpleNamespace(current_alert_types=[], soft_disable_timer=0)
  vars(drive)['sm'] = _Sm()
  for fingerprint in ("SUBARU_LEGACY_2025", "SUBARU_IMPREZA_2025", "SUBARU_CROSSTREK_2025"):
    drive.CP = structs.CarParams(carFingerprint=fingerprint, passive=True)
    drive.AM = AlertManager()
    drive.legacy_2025_green_wheel_active = True
    drive.sm.frame += 1
    data['carControl'].hudControl.lanesVisible = False
    data['carControl'].hudControl.visualAlert = structs.CarControl.HUDControl.VisualAlert.steerRequired
    data['carControl'].hudControl.audibleAlert = structs.CarControl.HUDControl.AudibleAlert.warningSoft

    cs = structs.CarState(canValid=True, canTimeout=False)
    cs.cruiseState.available = True

    drive.update_alerts(cs)
    assert not drive.legacy_2025_green_wheel_active
    assert drive.AM.current_alert.alert_type == ""

    drive.CP.passive = False
    drive.sm.frame += 1
    drive.update_alerts(cs)
    if fingerprint == "SUBARU_LEGACY_2025":
      assert drive.AM.current_alert.alert_type == "lkaHandsOnWheel/warning"
      assert drive.AM.current_alert.audible_alert == log.SelfdriveState.AudibleAlert.warningSoft

      data['carControl'].hudControl.audibleAlert = structs.CarControl.HUDControl.AudibleAlert.none
      drive.sm.frame += 1
      drive.update_alerts(cs)
      assert drive.AM.current_alert.alert_type == "lkaHandsOnWheel/warning"
      assert drive.AM.current_alert.audible_alert == log.SelfdriveState.AudibleAlert.none

      data['carControl'].hudControl.lanesVisible = True
      data['carControl'].hudControl.visualAlert = structs.CarControl.HUDControl.VisualAlert.none
      drive.sm.frame += 1
      drive.update_alerts(cs)
      assert drive.legacy_2025_green_wheel_active
      assert drive.AM.current_alert.alert_type == "legacy2025AolEngage/enable"
    else:
      data['carControl'].hudControl.lanesVisible = True
      data['carControl'].hudControl.visualAlert = structs.CarControl.HUDControl.VisualAlert.none
      drive.sm.frame += 1
      drive.update_alerts(cs)
      assert drive.legacy_2025_green_wheel_active
      assert drive.AM.current_alert.alert_type == "legacy2025AolEngage/enable"


def test_legacy_2025_manumatic_driver_monitoring_isolation(tmp_path):
  from unittest.mock import patch
  from openpilot.cereal import messaging
  from openpilot.common.params import Params
  from openpilot.selfdrive.monitoring.dmonitoringd import _read_allow_manumatic
  from openpilot.selfdrive.monitoring.policy import DriverMonitoring

  params = Params(str(tmp_path))
  assert _read_allow_manumatic(params) is None
  for fingerprint, expected in (("SUBARU_OUTBACK_2023", False), ("SUBARU_LEGACY_2025", True),
                                ("SUBARU_IMPREZA_2025", True), ("SUBARU_CROSSTREK_2025", True)):
    params.put("CarParams", structs.CarParams(carFingerprint=fingerprint).to_bytes(), block=True)
    assert _read_allow_manumatic(params) is expected

  car_state = structs.CarState(vEgo=10.0, gearShifter=structs.CarState.GearShifter.manumatic)
  selfdrive_state = messaging.new_message('selfdriveState').selfdriveState
  model_v2 = messaging.new_message('modelV2').modelV2
  model_v2.meta.disengagePredictions.brakeDisengageProbs = [0.0]
  extrinsics = messaging.new_message('extrinsicsCalibration').extrinsicsCalibration
  extrinsics.rpyCalib = [0.0, 0.0, 0.0]
  driver_state = messaging.new_message('driverStateV2').driverStateV2
  driver_state.leftDriverData.faceOrientation = [0.0, 0.0, 0.0]
  driver_state.leftDriverData.facePosition = [0.0, 0.0]
  driver_state.leftDriverData.faceOrientationStd = [0.0, 0.0]
  driver_state.leftDriverData.facePositionStd = [0.0, 0.0]
  sm = {
    'carState': car_state,
    'selfdriveState': selfdrive_state,
    'modelV2': model_v2,
    'extrinsicsCalibration': extrinsics,
    'driverStateV2': driver_state,
  }

  with patch('openpilot.selfdrive.monitoring.policy.Params', return_value=params):
    default_dm = DriverMonitoring(always_on=True)
    default_dm.awareness = 0.8
    default_dm.run_step(sm)
    assert default_dm.awareness == 1.0

    legacy_dm = DriverMonitoring(always_on=True, allow_manumatic=True)
    legacy_dm.run_step(sm)
    car_state.gearShifter = structs.CarState.GearShifter.drive
    drive_dm = DriverMonitoring(always_on=True, allow_manumatic=True)
    drive_dm.run_step(sm)
    assert legacy_dm.awareness == drive_dm.awareness < 1.0


def test_sync_legacy_card_lateral_sets_aol_unlatched_without_corrupting_lka_mode():
  from opendbc.car.subaru.carstate import CarState
  from opendbc.car.subaru.interface import CarInterface
  from opendbc.car.subaru.values import CAR, FROGGER_ANGLE_SIBLINGS
  from openpilot.starpilot.car.subaru.aol import create_intent, sync_legacy_card_lateral

  for car in (CAR.SUBARU_LEGACY_2025, *FROGGER_ANGLE_SIBLINGS):
    cp = CarInterface.get_non_essential_params(car)
    cp.alternativeExperience = 32
    cs_obj = CarState(cp)
    cs_obj.aol_enabled = True
    cs_obj.lka_enabled = False
    cs_obj.lka_armed = False
    cs_obj.lateral_off = False
    intent = create_intent(cp, AolSettings(True, 0., 0, 0, (0, 0, 0), (0, 0, 0)))
    card = SimpleNamespace(CP=cp, CI=SimpleNamespace(CS=cs_obj), aol_card_intent=intent)

    cs = state()
    cs.cruiseState.available = True
    cc = structs.CarControl(enabled=False)
    cc.hudControl.lanesVisible = False

    # Case 1: unlatched after Park (no pending/deferred main) -> aol_unlatched=True and LKA state preserved.
    sync_legacy_card_lateral(card, cs, cc.as_reader())
    assert cs_obj.aol_unlatched
    assert not cs_obj.lateral_off
    assert not cs_obj.lka_armed

    # Case 2: _deferred_park_main or _pending_main_ns or allowed_latch clears aol_unlatched.
    intent._deferred_park_main = True
    sync_legacy_card_lateral(card, cs, cc.as_reader())
    assert not cs_obj.aol_unlatched
    intent._deferred_park_main = False
    intent._pending_main_ns = 123
    sync_legacy_card_lateral(card, cs, cc.as_reader())
    assert not cs_obj.aol_unlatched
    intent._pending_main_ns = 0
    intent.allowed_latch = True
    sync_legacy_card_lateral(card, cs, cc.as_reader())
    assert not cs_obj.aol_unlatched
    # Case 3: when latched with AOL enabled and lanesVisible=False, both Legacy and siblings reconcile lateral_off.
    assert cs_obj.lateral_off


def test_subaru_unlatched_comma_screen_alert_across_frogger_siblings():
  import time
  from unittest.mock import Mock
  from openpilot.cereal import log, messaging
  from openpilot.common.params import Params
  from openpilot.selfdrive.selfdrived.alertmanager import AlertManager
  from openpilot.selfdrive.selfdrived.events import Events, Priority as AlertPriority
  from openpilot.selfdrive.selfdrived.selfdrived import SelfdriveD
  from openpilot.starpilot.controllers.mode_actions import SwitchbackCooldown

  now = time.monotonic_ns()
  names = ('deviceState', 'carControl', 'longitudinalPlan', 'starpilotLongitudinalPlan', 'modelV2', 'slcState')
  data = {name: getattr(messaging.new_message(name), name) for name in names}
  Gear = structs.CarState.GearShifter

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

  def _make_drive(fingerprint: str):
    drive = SelfdriveD.__new__(SelfdriveD)
    drive.CP = structs.CarParams(carFingerprint=fingerprint, passive=False)
    drive.enabled = False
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
    drive.aol_last_intent = SimpleNamespace(settingsQualified=True, allowedLatch=False, lateralArmed=False)
    vars(drive)['state_machine'] = SimpleNamespace(current_alert_types=[], soft_disable_timer=0)
    vars(drive)['sm'] = _Sm()
    data['carControl'].hudControl.lanesVisible = True
    data['carControl'].hudControl.visualAlert = structs.CarControl.HUDControl.VisualAlert.none
    data['carControl'].hudControl.audibleAlert = structs.CarControl.HUDControl.AudibleAlert.none
    return drive

  def _step(drive, cs, count=1):
    for _ in range(count):
      drive.sm.frame += 1
      drive.update_alerts(cs)

  for fingerprint in ("SUBARU_LEGACY_2025", "SUBARU_IMPREZA_2025", "SUBARU_CROSSTREK_2025"):
    # Debounced in Drive: silent for ticks 1..39, active on tick 40 with exact text and zero sound/visuals.
    drive = _make_drive(fingerprint)
    cs = state()
    cs.gearShifter = Gear.drive
    cs.cruiseState.available = True
    _step(drive, cs, 39)
    assert drive.AM.current_alert.alert_type != "subaruAolUnlatched/warning"
    _step(drive, cs, 1)
    alert = drive.AM.current_alert
    assert alert.alert_type == "subaruAolUnlatched/warning"
    assert alert.alert_text_1 == "Steering Off"
    assert alert.alert_text_2 == "Cycle Cruise Main or Engage ACC"
    assert alert.audible_alert == log.SelfdriveState.AudibleAlert.none
    assert alert.visual_alert == structs.CarControl.HUDControl.VisualAlert.none
    assert alert.priority == AlertPriority.LOW

    # Clears immediately when Cruise Main turns off, ACC engages, allowedLatch=True, or shifting to Park.
    cs.cruiseState.available = False
    _step(drive, cs, 1)
    assert drive.AM.current_alert.alert_type != "subaruAolUnlatched/warning"

    cs.cruiseState.available = True
    _step(drive, cs, 40)
    assert drive.AM.current_alert.alert_type == "subaruAolUnlatched/warning"
    cs.cruiseState.enabled = True
    _step(drive, cs, 1)
    assert drive.AM.current_alert.alert_type != "subaruAolUnlatched/warning"

    cs.cruiseState.enabled = False
    _step(drive, cs, 40)
    assert drive.AM.current_alert.alert_type == "subaruAolUnlatched/warning"
    drive.aol_last_intent.allowedLatch = True
    _step(drive, cs, 1)
    assert drive.AM.current_alert.alert_type != "subaruAolUnlatched/warning"

    drive.aol_last_intent.allowedLatch = False
    _step(drive, cs, 40)
    assert drive.AM.current_alert.alert_type == "subaruAolUnlatched/warning"
    cs.gearShifter = Gear.park
    _step(drive, cs, 1)
    assert drive.AM.current_alert.alert_type != "subaruAolUnlatched/warning"

    # Manumatic also shows alert after 40 ticks.
    drive = _make_drive(fingerprint)
    cs_m = state()
    cs_m.gearShifter = Gear.manumatic
    cs_m.cruiseState.available = True
    _step(drive, cs_m, 40)
    assert drive.AM.current_alert.alert_type == "subaruAolUnlatched/warning"

    # Suppressed in Park, Reverse, passive=True, settingsQualified=False, and manual AOL lateral_off.
    for setup_fn in (
      lambda d, s: setattr(s, 'gearShifter', Gear.park),
      lambda d, s: setattr(s, 'gearShifter', Gear.reverse),
      lambda d, s: setattr(d.CP, 'passive', True),
      lambda d, s: setattr(d.aol_last_intent, 'settingsQualified', False),
      lambda d, s: setattr(data['carControl'].hudControl, 'lanesVisible', False),
    ):
      d_sup = _make_drive(fingerprint)
      cs_sup = state()
      cs_sup.gearShifter = Gear.drive
      cs_sup.cruiseState.available = True
      setup_fn(d_sup, cs_sup)
      _step(d_sup, cs_sup, 45)
      assert d_sup.AM.current_alert.alert_type != "subaruAolUnlatched/warning"

  # In LKA-only mode on SUBARU_LEGACY_2025 (lanesVisible=False), alert still fires after 40 ticks.
  d_lka = _make_drive("SUBARU_LEGACY_2025")
  d_lka.aol_settings = AolSettings(False, 0., 0, 0, (0, 0, 0), (0, 0, 0), lka_enabled=True)
  data['carControl'].hudControl.lanesVisible = False
  cs_lka = state()
  cs_lka.gearShifter = Gear.drive
  cs_lka.cruiseState.available = True
  _step(d_lka, cs_lka, 40)
  assert d_lka.AM.current_alert.alert_type == "subaruAolUnlatched/warning"


def test_subaru_soft_disable_comma_screen_alert():
  import time
  from unittest.mock import Mock
  from opendbc.car.subaru.values import CAR, FROGGER_ANGLE_SIBLINGS
  from openpilot.cereal import log, messaging
  from openpilot.common.params import Params
  from openpilot.selfdrive.selfdrived.alertmanager import AlertManager
  from openpilot.selfdrive.selfdrived.events import Events, Priority as AlertPriority
  from openpilot.selfdrive.selfdrived.selfdrived import SelfdriveD
  from openpilot.starpilot.controllers.mode_actions import SwitchbackCooldown

  now = time.monotonic_ns()
  names = ('deviceState', 'carControl', 'longitudinalPlan', 'starpilotLongitudinalPlan', 'modelV2', 'slcState')
  data = {name: getattr(messaging.new_message(name), name) for name in names}
  Gear = structs.CarState.GearShifter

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

  def _make_drive(fingerprint: str, *, green_wheel_active: bool = True, lanes_visible: bool = True):
    drive = SelfdriveD.__new__(SelfdriveD)
    drive.CP = structs.CarParams(carFingerprint=fingerprint, passive=False, openpilotLongitudinalControl=False)
    drive.enabled = False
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
    drive.legacy_2025_green_wheel_active = green_wheel_active
    drive.subaru_unlatched_drive_ticks = 0
    drive.aol_settings = AolSettings(True, 0., 0, 0, (0, 0, 0), (0, 0, 0), lka_enabled=False)
    drive.aol_last_intent = SimpleNamespace(settingsQualified=True, allowedLatch=True, lateralArmed=False)
    vars(drive)['state_machine'] = SimpleNamespace(current_alert_types=[], soft_disable_timer=0)
    vars(drive)['sm'] = _Sm()
    data['carControl'].hudControl.lanesVisible = lanes_visible
    data['carControl'].hudControl.visualAlert = structs.CarControl.HUDControl.VisualAlert.none
    data['carControl'].hudControl.audibleAlert = structs.CarControl.HUDControl.AudibleAlert.none
    return drive

  def _step(drive, cs, count=1):
    for _ in range(count):
      drive.sm.frame += 1
      drive.update_alerts(cs)

  for fingerprint in sorted(FROGGER_ANGLE_SIBLINGS | {CAR.SUBARU_LEGACY_2025}):
    # Drive & Manumatic: immediate alert on tick 1 when mid-drive latched (allowedLatch=True).
    for gear in (Gear.drive, Gear.manumatic):
      drive = _make_drive(fingerprint, green_wheel_active=True, lanes_visible=True)
      cs = state()
      cs.gearShifter = gear
      cs.cruiseState.available = True
      cs.carFaultedNonCritical = True
      _step(drive, cs, 1)
      alert = drive.AM.current_alert
      assert alert.alert_type == "subaruSoftDisable/warning"
      assert alert.alert_text_1 == "EyeSight Temporarily Disabled"
      assert alert.alert_text_2 == "No restart needed — resumes automatically"
      assert alert.audible_alert == log.SelfdriveState.AudibleAlert.none
      assert alert.visual_alert == structs.CarControl.HUDControl.VisualAlert.none
      assert alert.priority == AlertPriority.LOW

      # Clears immediately on tick 1 when soft disable ends.
      cs.carFaultedNonCritical = False
      _step(drive, cs, 1)
      assert drive.AM.current_alert.alert_type != "subaruSoftDisable/warning"

    # Cold/unlatched with cruiseState.available=True: soft disable wins and keeps unlatched debounce at 0.
    drive_u = _make_drive(fingerprint, green_wheel_active=False, lanes_visible=False)
    drive_u.aol_last_intent.allowedLatch = False
    cs_u = state()
    cs_u.gearShifter = Gear.drive
    cs_u.cruiseState.available = True
    cs_u.carFaultedNonCritical = True
    _step(drive_u, cs_u, 45)
    assert drive_u.AM.current_alert.alert_type == "subaruSoftDisable/warning"
    assert drive_u.subaru_unlatched_drive_ticks == 0

    # Cold start with cruiseState.available=False (before Cruise Main can latch) still displays soft disable.
    drive_c = _make_drive(fingerprint, green_wheel_active=False, lanes_visible=False)
    drive_c.aol_last_intent.allowedLatch = False
    cs_c = state()
    cs_c.gearShifter = Gear.drive
    cs_c.cruiseState.available = False
    cs_c.carFaultedNonCritical = True
    _step(drive_c, cs_c, 1)
    assert drive_c.AM.current_alert.alert_type == "subaruSoftDisable/warning"

    # Suppressed in Park, Reverse, passive=True, openpilotLongitudinalControl=True, and fault/inhibit states.
    for setup_fn in (
      lambda d, s: setattr(s, 'gearShifter', Gear.park),
      lambda d, s: setattr(s, 'gearShifter', Gear.reverse),
      lambda d, s: setattr(d.CP, 'passive', True),
      lambda d, s: setattr(d.CP, 'openpilotLongitudinalControl', True),
      lambda d, s: setattr(s, 'accFaulted', True),
      lambda d, s: setattr(s, 'steerFaultPermanent', True),
      lambda d, s: setattr(s, 'doorOpen', True),
      lambda d, s: setattr(s, 'seatbeltUnlatched', True),
      lambda d, s: setattr(s, 'canValid', False),
      lambda d, s: setattr(s, 'canTimeout', True),
    ):
      d_sup = _make_drive(fingerprint)
      cs_sup = state()
      cs_sup.gearShifter = Gear.drive
      cs_sup.cruiseState.available = True
      cs_sup.carFaultedNonCritical = True
      setup_fn(d_sup, cs_sup)
      _step(d_sup, cs_sup, 5)
      assert d_sup.AM.current_alert.alert_type != "subaruSoftDisable/warning"


def test_legacy_2025_mid_drive_soft_disable_pauses_without_unlatching_and_preserves_transport():
  from opendbc.car.subaru.carstate import CarState
  from opendbc.car.subaru.interface import CarInterface
  from opendbc.car.subaru.values import CAR, FROGGER_ANGLE_SIBLINGS
  from openpilot.starpilot.aol.tests.test_subaru_temporary_eps import baseline
  from openpilot.starpilot.car.subaru.aol import create_intent, sync_legacy_card_lateral
  from openpilot.starpilot.tests.test_ford_reverse_intent import NOW, PRODUCER, change, sample

  for car in (CAR.SUBARU_LEGACY_2025, *sorted(FROGGER_ANGLE_SIBLINGS)):
    cp = CarInterface.get_non_essential_params(car)
    cp.alternativeExperience = 32
    cs_obj = CarState(cp)
    cs_obj.aol_enabled = True
    cs_obj.lka_enabled = (car == CAR.SUBARU_LEGACY_2025)
    cs_obj.lka_armed = cs_obj.lka_enabled
    cs_obj.lateral_off = False
    intent = create_intent(cp, AolSettings(True, 0., 0, 0, (0, 0, 0), (0, 0, 0), lka_enabled=cs_obj.lka_enabled))
    card = SimpleNamespace(CP=cp, CI=SimpleNamespace(CS=cs_obj), aol_card_intent=intent)
    cc = structs.CarControl(enabled=False)
    cc.hudControl.lanesVisible = not cs_obj.lka_armed

    # Cold/unlatched soft disable prevents arming.
    cs = state()
    observe(intent, cs, 1_000_000, 1_000_000, False)
    cs_obj.cruise_soft_disable = True
    intent.observe_vehicle_state(cs_obj)
    cs.cruiseState.available = False
    observe(intent, cs, 10_000_000, 1_000_000, False)
    assert not intent.allowed_latch
    assert not intent.pause_lateral

    # Latched normally on fresh MAIN edge once clear.
    cs_obj.cruise_soft_disable = False
    intent.observe_vehicle_state(cs_obj)
    cs.cruiseState.available = True
    observe(intent, cs, 20_000_000, 10_000_000, False)
    observe(intent, cs, 30_000_000, 20_000_000, False)
    assert intent.allowed_latch
    sync_legacy_card_lateral(card, cs, cc.as_reader())
    assert cs_obj.aol_latched and not cs_obj.aol_unlatched

    # Mid-drive Cruise_Soft_Disable pauses lateral output without dropping allowed_latch or corrupting LKA mode.
    cs_obj.cruise_soft_disable = True
    intent.observe_vehicle_state(cs_obj)
    observe(intent, cs, 40_000_000, 30_000_000, False)
    assert intent.allowed_latch
    assert intent.pause_lateral
    sync_legacy_card_lateral(card, cs, cc.as_reader())
    assert cs_obj.aol_latched and not cs_obj.aol_unlatched
    assert cs_obj.lka_armed == (car == CAR.SUBARU_LEGACY_2025)
    assert not cs_obj.lateral_off

    # Recovery clears pause_lateral immediately while preserving latch.
    cs_obj.cruise_soft_disable = False
    intent.observe_vehicle_state(cs_obj)
    observe(intent, cs, 50_000_000, 40_000_000, False)
    assert intent.allowed_latch
    assert not intent.pause_lateral

    # Turning Cruise Main OFF during soft disable unlatches and clears pause_lateral cleanly.
    cs_obj.cruise_soft_disable = True
    intent.observe_vehicle_state(cs_obj)
    observe(intent, cs, 60_000_000, 50_000_000, False)
    assert intent.pause_lateral
    cs.cruiseState.available = False
    observe(intent, cs, 70_000_000, 60_000_000, False)
    assert not intent.allowed_latch
    assert not intent.pause_lateral

  # TransportPauseFeedback accepts paused transition (desiredLateral: True -> False) without resetting.
  cp_t, st_t, fb_t = baseline(candidate=CAR.SUBARU_LEGACY_2025)
  stamp_t = NOW
  sm_off, _ = sample(cp_t, stamp_t + 10_000_000, stamp_t + 10_000_000, 2,
                     active=False, requested=False, allowed=False, event_stamp=stamp_t + 10_000_000)
  change(sm_off, 'aolAxisState', lambda a: setattr(a, 'desiredLateral', False))
  assert not fb_t.observe(sm_off, cp_t, st_t, stamp_t + 10_000_000,
                          latched=True, intent_producer_session=PRODUCER, intent_paused=True)
  assert not fb_t.failed
  sm_rec, _ = sample(cp_t, stamp_t + 20_000_000, stamp_t + 20_000_000, 3,
                     active=True, requested=True, allowed=True, event_stamp=stamp_t + 20_000_000)
  assert not fb_t.observe(sm_rec, cp_t, st_t, stamp_t + 20_000_000,
                          latched=True, intent_producer_session=PRODUCER, intent_paused=False)
  assert not fb_t.failed


def test_legacy_2025_drive_park_drive_auto_rearms_without_main_cycle():
  from opendbc.car.subaru.interface import CarInterface
  from opendbc.car.subaru.values import CAR, FROGGER_ANGLE_SIBLINGS
  from openpilot.starpilot.car.subaru.aol import PARK_REARM_SETTLE_NS, create_intent

  Gear = structs.CarState.GearShifter
  ButtonEvent = structs.CarState.ButtonEvent
  settings = AolSettings(True, 0., 0, 0, (0, 0, 0), (0, 0, 0))

  for candidate in sorted(FROGGER_ANGLE_SIBLINGS | {CAR.SUBARU_LEGACY_2025}):
    cp = CarInterface.get_non_essential_params(candidate)
    cp.alternativeExperience = 32

    # 1. Warm Drive -> Park (>= 250 ms) -> Reverse -> Drive (with 1 stale fault tick) auto re-arms.
    intent = create_intent(cp, settings)
    cs = state()
    observe(intent, cs, 1_000_000, 1_000_000, False)
    cs.cruiseState.available = True
    observe(intent, cs, 10_000_000, 1_000_000, False)
    observe(intent, cs, 20_000_000, 10_000_000, False)
    assert intent.allowed_latch

    # Shift to Park: fault_active clears latch, settle timer starts once unlatched.
    cs.gearShifter = Gear.park
    observe(intent, cs, 30_000_000, 20_000_000, True)
    assert not intent.allowed_latch
    assert not intent._deferred_park_main
    observe(intent, cs, 30_000_000 + PARK_REARM_SETTLE_NS - 1, 20_000_000, True)
    assert not intent._deferred_park_main
    observe(intent, cs, 30_000_000 + PARK_REARM_SETTLE_NS, 20_000_000, True)
    assert intent._deferred_park_main

    # Shift through Reverse, then to Drive with 1 stale fault_active=True tick before clearing.
    cs.gearShifter = Gear.reverse
    t = 30_000_000 + PARK_REARM_SETTLE_NS + 10_000_000
    observe(intent, cs, t, t, True)
    assert intent._deferred_park_main
    assert not intent.allowed_latch

    cs.gearShifter = Gear.drive
    t += 10_000_000
    observe(intent, cs, t, t, True)
    assert not intent.allowed_latch
    assert intent._deferred_park_main  # stale Drive fault must not consume deferred Park intent

    t_clear = t + 10_000_000
    observe(intent, cs, t_clear, t_clear, False)
    assert intent.allowed_latch

    # 2. Brief (< 250 ms) Park blip does NOT set _deferred_park_main or auto re-arm.
    cs.gearShifter = Gear.park
    t = t_clear + 10_000_000
    observe(intent, cs, t, t, True)
    assert not intent.allowed_latch
    t += 50_000_000
    observe(intent, cs, t, t, True)
    assert not intent._deferred_park_main
    cs.gearShifter = Gear.drive
    t += 10_000_000
    observe(intent, cs, t, t, False)
    t += 10_000_000
    observe(intent, cs, t, t, False)
    assert not intent.allowed_latch

    # 3. Main OFF, Cancel press, accFaulted, and steerFaultPermanent in Park clear _deferred_park_main.
    for clear_reason in ("main_off", "cancel", "acc_fault", "steer_perm"):
      case_intent = create_intent(cp, settings)
      case_cs = state()
      observe(case_intent, case_cs, 1_000_000, 1_000_000, False)
      case_cs.cruiseState.available = True
      observe(case_intent, case_cs, 10_000_000, 1_000_000, False)
      observe(case_intent, case_cs, 20_000_000, 10_000_000, False)
      assert case_intent.allowed_latch
      case_cs.gearShifter = Gear.park
      observe(case_intent, case_cs, 30_000_000, 30_000_000, True)
      observe(case_intent, case_cs, 30_000_000 + PARK_REARM_SETTLE_NS, 30_000_000, True)
      assert case_intent._deferred_park_main

      if clear_reason == "main_off":
        case_cs.cruiseState.available = False
      elif clear_reason == "cancel":
        case_cs.buttonEvents = [ButtonEvent.new_message(type=ButtonEvent.Type.cancel, pressed=True)]
      elif clear_reason == "acc_fault":
        case_cs.accFaulted = True
      elif clear_reason == "steer_perm":
        case_cs.steerFaultPermanent = True
      t_f = 30_000_000 + PARK_REARM_SETTLE_NS + 10_000_000
      observe(case_intent, case_cs, t_f, t_f, True)
      assert not case_intent._deferred_park_main
      case_cs.buttonEvents = []
      case_cs.accFaulted = False
      case_cs.steerFaultPermanent = False
      if clear_reason != "main_off":
        case_cs.gearShifter = Gear.drive
        t_f += 10_000_000
        observe(case_intent, case_cs, t_f, t_f, False)
        t_f += 10_000_000
        observe(case_intent, case_cs, t_f, t_f, False)
        assert not case_intent.allowed_latch

    # 4. Door open or seatbelt unlatched in Drive holds _deferred_park_main until closed/buckled, then arms.
    for blocker in ("door", "seatbelt"):
      blk_intent = create_intent(cp, settings)
      blk_cs = state()
      observe(blk_intent, blk_cs, 1_000_000, 1_000_000, False)
      blk_cs.cruiseState.available = True
      observe(blk_intent, blk_cs, 10_000_000, 1_000_000, False)
      observe(blk_intent, blk_cs, 20_000_000, 10_000_000, False)
      assert blk_intent.allowed_latch
      blk_cs.gearShifter = Gear.park
      observe(blk_intent, blk_cs, 30_000_000, 30_000_000, True)
      observe(blk_intent, blk_cs, 30_000_000 + PARK_REARM_SETTLE_NS, 30_000_000, True)
      assert blk_intent._deferred_park_main

      blk_cs.gearShifter = Gear.drive
      if blocker == "door":
        blk_cs.doorOpen = True
      else:
        blk_cs.seatbeltUnlatched = True
      t_b = 30_000_000 + PARK_REARM_SETTLE_NS + 10_000_000
      observe(blk_intent, blk_cs, t_b, t_b, False)
      assert not blk_intent.allowed_latch
      assert blk_intent._deferred_park_main

      blk_cs.doorOpen = False
      blk_cs.seatbeltUnlatched = False
      t_b += 10_000_000
      observe(blk_intent, blk_cs, t_b, t_b, False)
      assert blk_intent.allowed_latch


def test_legacy_2025_warm_stop_brake_creep_clears_initial_wait_and_resets_on_unlatch():
  from types import SimpleNamespace
  from opendbc.car.subaru.interface import CarInterface
  from opendbc.car.subaru.values import CAR
  from openpilot.cereal import log
  from openpilot.selfdrive.selfdrived.events import Events
  from openpilot.selfdrive.selfdrived.selfdrived import SelfdriveD
  from openpilot.starpilot.aol.runtime import AxisDecision

  Gear = structs.CarState.GearShifter
  AlertLevel = log.DriverMonitoringState.AlertLevel
  data = {
    'modelV2': SimpleNamespace(),
    'extrinsicsCalibration': SimpleNamespace(calStatus=log.ExtrinsicsCalibration.Status.calibrated),
    'driverMonitoringState': SimpleNamespace(lockout=False, alwaysOnLockout=False, alertLevel=AlertLevel.none),
  }

  class _Sm:
    def all_checks(self, keys):
      return all(k in data for k in keys)

    def __getitem__(self, key):
      return data[key]

  drive = SelfdriveD.__new__(SelfdriveD)
  drive.CP = CarInterface.get_non_essential_params(CAR.SUBARU_LEGACY_2025)
  drive.CP.alternativeExperience = 32
  drive.enabled = False
  drive.active = False
  drive.initialized = True
  drive.events = Events()
  drive.aol_settings = AolSettings(True, 0., 0, 0, (0, 0, 0), (0, 0, 0), lka_enabled=False)
  drive.aol_dm_lateral_inhibit = False
  drive.aol_authority_lost = False
  drive._subaru_aol_latch_granted = False
  drive.aol_session_id = "test-session"
  drive.aol_car_state_log_ns = 0
  drive.aol_axis_decision = AxisDecision()
  drive.nostalgia_paddle_cancel = False
  drive.aol_cruise_main_required = True
  drive.car_state_samples = ()
  drive.car_state_envelopes = ()
  vars(drive)['sm'] = _Sm()

  def _cs(*, standstill: bool, v_ego: float, brake: bool):
    cs = state()
    cs.canValid = True
    cs.gearShifter = Gear.drive
    cs.cruiseState.available = True
    cs.standstill = standstill
    cs.vEgo = v_ego
    cs.vEgoRaw = v_ego
    cs.brakePressed = brake
    return cs

  intent = SimpleNamespace(settingsQualified=True, allowedLatch=True, lateralArmed=True,
                           pauseLateral=False, pauseLongitudinal=False, optionalSetRelease=False)
  native = SimpleNamespace(compatible=True, protocolVersion=1, axisSessionId="test-session",
                           requestedLateral=False, lateralAllowed=False,
                           requestedLongitudinal=False, longitudinalAllowed=False, pandaInventory=())

  # 1. Before first grant after arming, initial_wait holds off lateral during brake-creep.
  decision = drive._decide_aol_axes(_cs(standstill=False, v_ego=0.6, brake=True), intent, native)
  assert not decision.desired_lateral
  assert not drive._subaru_aol_latch_granted

  # 2. Releasing brake enables request, and native grant sets _subaru_aol_latch_granted.
  decision = drive._decide_aol_axes(_cs(standstill=False, v_ego=0.6, brake=False), intent, native)
  assert decision.desired_lateral
  native.requestedLateral = True
  native.lateralAllowed = True
  decision = drive._decide_aol_axes(_cs(standstill=False, v_ego=0.6, brake=False), intent, native)
  assert decision.lateral_active
  assert drive._subaru_aol_latch_granted

  # 3. Stop at a red light withdraws native grant without losing latch history; brake-creep re-engages immediately.
  decision = drive._decide_aol_axes(_cs(standstill=True, v_ego=0.0, brake=True), intent, native)
  assert not decision.desired_lateral
  native.requestedLateral = False
  native.lateralAllowed = False
  decision = drive._decide_aol_axes(_cs(standstill=True, v_ego=0.0, brake=True), intent, native)
  assert not decision.desired_lateral
  assert drive._subaru_aol_latch_granted

  decision = drive._decide_aol_axes(_cs(standstill=False, v_ego=0.6, brake=True), intent, native)
  assert decision.desired_lateral

  # 4. Native denial while requested or disarming resets _subaru_aol_latch_granted so initial_wait re-applies.
  native.requestedLateral = True
  native.lateralAllowed = False
  decision = drive._decide_aol_axes(_cs(standstill=False, v_ego=0.6, brake=True), intent, native)
  assert not drive._subaru_aol_latch_granted
  assert not decision.desired_lateral

  native.requestedLateral = True
  native.lateralAllowed = True
  drive._decide_aol_axes(_cs(standstill=False, v_ego=0.6, brake=False), intent, native)
  assert drive._subaru_aol_latch_granted

  intent.allowedLatch = False
  intent.lateralArmed = False
  native.requestedLateral = False
  native.lateralAllowed = False
  drive._decide_aol_axes(_cs(standstill=False, v_ego=0.6, brake=False), intent, native)
  assert not drive._subaru_aol_latch_granted
