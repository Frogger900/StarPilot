"""Inactive intent cannot renew a source, an output deadline, or native authority."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from openpilot.cereal import messaging
from openpilot.starpilot.aol.runtime import AxisDecision
from openpilot.starpilot.aol.wire import IntentState
from openpilot.starpilot.aol.tests.test_subaru_temporary_eps import baseline, stopped_feedback, leases
from openpilot.starpilot.tests.test_ford_reverse_intent import NOW, PRODUCER, SESSION, change, native_change, sample
from openpilot.starpilot.car.subaru.paused_intent import (
  record_stopped_intent, retain_paddle_denial, retain_stopped_source, retain_stopped_source_feedback,
)


def source_case(*, candidate=None, ever_active=True, gear='drive', brake=True):
  from opendbc.car.subaru.values import CAR
  cp, state, feedback, sm, native, stamp = stopped_feedback(
    candidate=candidate or CAR.SUBARU_IMPREZA_2020, ever_active=ever_active, gear=gear, brake=brake)
  for name in ('modelV2', 'extrinsicsCalibration', 'driverMonitoringState'):
    event = messaging.new_message(name, valid=True, logMonoTime=stamp)
    if name == 'extrinsicsCalibration':
      event.extrinsicsCalibration.calStatus = 'calibrated'
    sm.messages[name] = event.as_reader()
    sm.logMonoTime[name] = stamp
    sm.seen[name] = sm.valid[name] = sm.alive[name] = True
  sm.all_checks = lambda names: all(sm.seen[n] and sm.valid[n] and sm.alive[n] for n in names)
  intent = IntentState(PRODUCER, 2, stamp, stamp, stamp + 200_000_000, True, False, False, True, True)
  companion = SimpleNamespace(session=PRODUCER, integrity_epoch=0, last_drain_ok=True,
    latest=(stamp, True, intent), raw_projections={stamp: (intent, 0, PRODUCER)})
  sd = SimpleNamespace(CP=cp, sm=sm, aol_session_id=SESSION, aol_ever_active=ever_active,
    aol_authority_lost=False, enabled=False, active=False, aol_fault_reason='none', aol_last_intent=intent,
    aol_intent_companion=companion, aol_axis_decision=AxisDecision(native_acknowledged=True),
    events=SimpleNamespace(to_msg=lambda: sm['onroadEvents'], contains=lambda _kind: False))
  record_stopped_intent(sd, state, sm.messages['aolAxisState'], stamp)
  assert sd.aol_stopped_intent_proof is not None
  return sd, state, intent, stamp, feedback, native


def test_stopped_source_retains_original_intent_only_and_never_reanchors():
  sd, state, intent, stamp, feedback, _ = source_case()
  proof = sd.aol_stopped_intent_proof
  before = leases(feedback), feedback.signature, intent.validUntilMonoTime, sd.aol_axis_decision
  for age in (30_000_001, 35_000_000, 100_000_000, 190_000_000):
    assert retain_stopped_source(sd, state, intent, stamp, stamp + age)
    assert sd.aol_stopped_intent_proof is proof
    assert (leases(feedback), feedback.signature, intent.validUntilMonoTime, sd.aol_axis_decision) == before
  assert not retain_stopped_source(sd, state, intent, stamp, stamp + 200_000_001)
  assert not retain_stopped_source(sd, state, intent, stamp, stamp + 30_000_000)


@pytest.mark.parametrize('fault', ('moving', 'wheel_speed', 'main', 'acc', 'gas', 'regen', 'can', 'timeout',
  'eps', 'permanent', 'door', 'belt', 'sensors', 'driver_off', 'cancel', 'reverse', 'epoch', 'producer',
  'integrity', 'drain', 'future_pair', 'queue', 'critical', 'active_lat', 'desired_lat', 'active_long',
  'desired_long', 'enabled', 'authority_lost', 'new_state', 'off', 'settings', 'pause', 'raw_epoch',
  'model', 'calibration', 'dm', 'native_fault', 'native_stale', 'native_request', 'native_allow',
  'native_long', 'native_inventory', 'native_session', 'hard_event', 'user_off', 'no_history'))
def test_stopped_source_independent_vetoes_remain_authoritative(fault):
  sd, state, intent, stamp, _, native = source_case()
  physical = {'moving': ('standstill', False), 'wheel_speed': ('vEgoRaw', 0.1), 'gas': ('gasPressed', True),
    'regen': ('regenBraking', True), 'can': ('canValid', False), 'timeout': ('canTimeout', True),
    'eps': ('steerFaultTemporary', True), 'permanent': ('steerFaultPermanent', True), 'door': ('doorOpen', True),
    'belt': ('seatbeltUnlatched', True), 'sensors': ('vehicleSensorsInvalid', True), 'driver_off': ('steeringDisengage', True)}
  if fault in physical:
    setattr(state, *physical[fault])
  elif fault in ('main', 'acc'):
    setattr(state.cruiseState, 'available' if fault == 'main' else 'enabled', fault == 'acc')
  elif fault == 'cancel':
    state.buttonEvents = [{'type': 'cancel', 'pressed': True}]
  elif fault == 'reverse':
    state.gearShifter = 'reverse'
  elif fault in ('epoch', 'producer', 'integrity'):
    setattr(sd.aol_intent_companion, {'epoch': 'integrity_epoch', 'producer': 'session', 'integrity': 'last_drain_ok'}[fault],
      {'epoch': 1, 'producer': 'other', 'integrity': False}[fault])
  elif fault in ('drain', 'future_pair', 'queue'):
    setattr(sd, {'drain': 'aol_step_intent_drain_ok', 'future_pair': 'aol_selected_pair_future',
                 'queue': 'car_state_queue_invalid'}[fault], fault != 'drain')
  elif fault == 'critical':
    sd.aol_fault_reason = 'critical'
  elif fault in ('active_lat', 'desired_lat', 'active_long', 'desired_long'):
    field = {'active_lat': 'lateral_active', 'desired_lat': 'desired_lateral',
             'active_long': 'longitudinal_active', 'desired_long': 'desired_longitudinal'}[fault]
    sd.aol_axis_decision = replace(sd.aol_axis_decision, **{field: True})
  elif fault in ('enabled', 'authority_lost'):
    setattr(sd, 'enabled' if fault == 'enabled' else 'aol_authority_lost', True)
  elif fault == 'new_state':
    state = state.as_reader().as_builder()
  elif fault in ('off', 'settings', 'pause'):
    raw = replace(intent, **{'off': {'allowedLatch': False}, 'settings': {'settingsQualified': False},
                            'pause': {'pauseLateral': True}}[fault])
    sd.aol_intent_companion.latest = (stamp, True, raw)
    sd.aol_intent_companion.raw_projections[stamp] = (raw, 0, PRODUCER)
  elif fault == 'raw_epoch':
    sd.aol_intent_companion.raw_projections[stamp] = (intent, 1, PRODUCER)
  elif fault == 'model':
    sd.sm.valid['modelV2'] = False
  elif fault == 'calibration':
    change(sd.sm, 'extrinsicsCalibration', lambda c: setattr(c, 'calStatus', 'uncalibrated'))
  elif fault == 'dm':
    change(sd.sm, 'driverMonitoringState', lambda d: setattr(d, 'alwaysOnLockout', True))
  elif fault == 'native_fault':
    native_change(sd.sm, native, pandaInventory=(replace(native.pandaInventory[0], faults=1),))
  elif fault == 'native_stale':
    native_change(sd.sm, native, validUntilMonoTime=stamp)
  elif fault in ('native_request', 'native_allow', 'native_long'):
    native_change(sd.sm, native, **{{'native_request': 'requestedLateral', 'native_allow': 'lateralAllowed',
                                   'native_long': 'requestedLongitudinal'}[fault]: True})
  elif fault == 'native_inventory':
    native_change(sd.sm, native, pandaSerial='other', pandaInventory=(replace(native.pandaInventory[0], hardwareSerial='other'),))
  elif fault == 'native_session':
    native_change(sd.sm, native, axisSessionId='other')
  elif fault in ('hard_event', 'user_off'):
    change(sd.sm, 'onroadEvents', lambda e: setattr(e[0], 'immediateDisable' if fault == 'hard_event' else 'name',
      True if fault == 'hard_event' else 'buttonCancel'))
  elif fault == 'no_history':
    sd.aol_stopped_intent_proof = None
  else:
    raise AssertionError(fault)
  assert not retain_stopped_source(sd, state, intent, stamp, stamp + 35_000_000)


def test_stopped_source_zero_feedback_keeps_fixed_original_source_and_native_deadlines():
  cp, state, feedback, _, _, stamp = stopped_feedback()
  before = leases(feedback), feedback.signature, feedback.sequence
  now = stamp + 35_000_000
  sm, native = sample(cp, now, now, 3, active=False, requested=False, allowed=False, event_stamp=now)
  change(sm, 'aolAxisState', lambda a: (setattr(a, 'sourceCarStateMonoTime', 0),
    setattr(a, 'nativeAcknowledged', False), setattr(a, 'faultReason', 'availabilityPause'), setattr(a, 'intentIntegrityEpoch', 0)))
  change(sm, 'onroadEvents', lambda e: (setattr(e[0], 'name', 'commIssue'), setattr(e[0], 'userDisable', False), setattr(e[0], 'softDisable', True)))
  assert retain_stopped_source_feedback(feedback, sm, cp, state, sm['aolAxisState'], now, now,
    latched=True, producer=PRODUCER)
  assert not feedback.observe(sm, cp, state, now, latched=True, intent_producer_session=PRODUCER)
  assert (leases(feedback), feedback.signature, feedback.sequence) == before
  late = stamp + 200_000_001
  assert not retain_stopped_source_feedback(feedback, sm, cp, state, sm['aolAxisState'], now, late,
    latched=True, producer=PRODUCER)
  assert not native.requestedLateral and not native.lateralAllowed


def paused_case():
  cp, state, feedback, sm, native, stamp = stopped_feedback()
  state.steerFaultTemporary = True
  return cp, state, feedback, sm, native, stamp


def test_paused_restriction_keeps_only_intent_without_renewing_healthy_baselines():
  from openpilot.starpilot.car.subaru.paused_intent import retain_paused_restriction
  cp, state, feedback, sm, _, stamp = paused_case()
  before = leases(feedback), feedback.healthy_feedback_ns, feedback.healthy_native_ns
  assert retain_paused_restriction(feedback, sm, cp, state, sm['aolAxisState'], stamp, stamp,
    latched=True, producer=PRODUCER)
  assert not feedback.observe(sm, cp, state, stamp, latched=True, intent_producer_session=PRODUCER)
  assert (leases(feedback), feedback.healthy_feedback_ns, feedback.healthy_native_ns) == before
  assert not retain_paused_restriction(feedback, sm, cp, state, sm['aolAxisState'], stamp, stamp + 30_000_001,
    latched=True, producer=PRODUCER)


@pytest.mark.parametrize('fault', ('permanent', 'can', 'timeout', 'main', 'acc', 'cancel', 'reverse', 'gas',
  'regen', 'door', 'belt', 'sensors', 'driver_off', 'long', 'lat', 'ack', 'epoch', 'producer', 'critical',
  'native_request', 'native_allow', 'native_long', 'native_fault', 'native_stale', 'native_inventory',
  'hard_event', 'user_off', 'soft_event', 'failed', 'no_history', 'off', 'other_car'))
def test_paused_restriction_preserves_independent_fault_user_and_authority_vetoes(fault):
  from openpilot.starpilot.car.subaru.paused_intent import retain_paused_restriction
  cp, state, feedback, sm, native, stamp = paused_case()
  physical = {'permanent': ('steerFaultPermanent', True), 'can': ('canValid', False), 'timeout': ('canTimeout', True),
    'gas': ('gasPressed', True), 'regen': ('regenBraking', True), 'door': ('doorOpen', True),
    'belt': ('seatbeltUnlatched', True), 'sensors': ('vehicleSensorsInvalid', True), 'driver_off': ('steeringDisengage', True)}
  if fault in physical:
    setattr(state, *physical[fault])
  elif fault in ('main', 'acc'):
    setattr(state.cruiseState, 'available' if fault == 'main' else 'enabled', fault == 'acc')
  elif fault == 'cancel':
    state.buttonEvents = [{'type': 'cancel', 'pressed': True}]
  elif fault == 'reverse':
    state.gearShifter = 'reverse'
  elif fault in ('long', 'lat', 'ack', 'epoch', 'producer', 'critical'):
    field, value = {'long': ('desiredLongitudinal', True), 'lat': ('lateralActive', True), 'ack': ('nativeAcknowledged', False),
      'epoch': ('intentIntegrityEpoch', 1), 'producer': ('intentProducerSessionId', 'other'), 'critical': ('faultReason', 'critical')}[fault]
    change(sm, 'aolAxisState', lambda a: setattr(a, field, value))
  elif fault in ('native_request', 'native_allow', 'native_long'):
    native_change(sm, native, **{{'native_request': 'requestedLateral', 'native_allow': 'lateralAllowed',
      'native_long': 'longitudinalAllowed'}[fault]: True})
  elif fault == 'native_fault':
    native_change(sm, native, pandaInventory=(replace(native.pandaInventory[0], faults=1),))
  elif fault == 'native_stale':
    native_change(sm, native, validUntilMonoTime=stamp - 1)
  elif fault == 'native_inventory':
    native_change(sm, native, pandaSerial='other', pandaInventory=(replace(native.pandaInventory[0], hardwareSerial='other'),))
  elif fault in ('hard_event', 'user_off', 'soft_event'):
    change(sm, 'onroadEvents', lambda e: (setattr(e[0], 'name', 'controlsMismatch' if fault == 'hard_event' else
      'buttonCancel' if fault == 'user_off' else 'commIssue'), setattr(e[0],
      'immediateDisable' if fault == 'hard_event' else 'userDisable' if fault == 'user_off' else 'softDisable', True)))
  elif fault == 'failed':
    feedback.failed = True
  elif fault == 'no_history':
    feedback.healthy_feedback_ns = 0
  elif fault == 'other_car':
    cp.carFingerprint = 'SUBARU_OUTBACK'
  elif fault != 'off':
    raise AssertionError(fault)
  assert not retain_paused_restriction(feedback, sm, cp, state, sm['aolAxisState'], stamp, stamp,
    latched=fault != 'off', producer=PRODUCER)


def recovery_case(order='event-first'):
  cp, state, feedback, _, _, stamp = stopped_feedback()
  feedback.temporary_eps_event_ns = stamp
  feedback.pending_event = stamp + 10_000_000
  state.gasPressed = True
  now = stamp + 15_000_000
  event_stamp = stamp if order == 'axis-first' else feedback.pending_event
  axis_event = stamp if order == 'event-first' else feedback.pending_event
  sm, native = sample(cp, now, now, 3, active=False, requested=False, allowed=False, event_stamp=event_stamp)
  change(sm, 'aolAxisState', lambda a: (setattr(a, 'faultEventMonoTime', axis_event), setattr(a, 'intentIntegrityEpoch', 0)))
  event = sm.messages['onroadEvents'].as_builder()
  event.onroadEvents = [{'name': 'pcmDisable', 'userDisable': True},
    {'name': 'steerTempUnavailableSilent', 'warning': True}, {'name': 'gasPressedOverride', 'overrideLongitudinal': True}]
  sm.messages['onroadEvents'] = event.as_reader()
  return cp, state, feedback, sm, native, now


@pytest.mark.parametrize('order', ('event-first', 'axis-first', 'matched'))
def test_cleared_subaru_restriction_finishes_pending_join_without_renewing_authority(order):
  from openpilot.starpilot.car.subaru.paused_intent import retain_pending_restriction_recovery
  cp, state, feedback, sm, _, now = recovery_case(order)
  before = leases(feedback), feedback.signature, feedback.healthy_feedback_ns, feedback.healthy_native_ns
  stamp = sm.logMonoTime['aolAxisState']
  assert retain_pending_restriction_recovery(feedback, sm, cp, state, sm['aolAxisState'], stamp, now,
    latched=True, producer=PRODUCER)
  assert feedback.pending_event == feedback.temporary_eps_event_ns == 0
  assert (leases(feedback), feedback.signature, feedback.healthy_feedback_ns, feedback.healthy_native_ns) == before
  assert not sm['aolAxisState'].lateralActive and not sm['aolAxisState'].desiredLongitudinal


@pytest.mark.parametrize('fault', ('permanent', 'temporary', 'can', 'timeout', 'main', 'acc', 'cancel', 'reverse',
  'regen', 'door', 'belt', 'sensors', 'driver_off', 'long', 'lat', 'ack', 'epoch', 'producer', 'session', 'critical',
  'native_request', 'native_allow', 'native_long', 'native_fault', 'native_stale', 'native_inventory',
  'hard_event', 'user_off', 'soft_event', 'failed', 'no_history', 'off', 'new_event', 'no_warning',
  'no_pending', 'no_restriction', 'stale_source', 'future_source'))
def test_pending_subaru_recovery_does_not_bypass_independent_vetoes(fault):
  from openpilot.starpilot.car.subaru.paused_intent import retain_pending_restriction_recovery
  cp, state, feedback, sm, native, now = recovery_case()
  stamp = sm.logMonoTime['aolAxisState']
  physical = {'permanent': ('steerFaultPermanent', True), 'temporary': ('steerFaultTemporary', True),
    'can': ('canValid', False), 'timeout': ('canTimeout', True), 'regen': ('regenBraking', True), 'door': ('doorOpen', True),
    'belt': ('seatbeltUnlatched', True), 'sensors': ('vehicleSensorsInvalid', True), 'driver_off': ('steeringDisengage', True)}
  if fault in physical:
    setattr(state, *physical[fault])
  elif fault in ('main', 'acc'):
    setattr(state.cruiseState, 'available' if fault == 'main' else 'enabled', fault == 'acc')
  elif fault == 'cancel':
    state.buttonEvents = [{'type': 'cancel', 'pressed': True}]
  elif fault == 'reverse':
    state.gearShifter = 'reverse'
  elif fault in ('long', 'lat', 'ack', 'epoch', 'producer', 'session', 'critical', 'stale_source', 'future_source'):
    field, value = {'long': ('desiredLongitudinal', True), 'lat': ('lateralActive', True), 'ack': ('nativeAcknowledged', False),
      'epoch': ('intentIntegrityEpoch', 1), 'producer': ('intentProducerSessionId', 'other'), 'session': ('faultSessionId', 'other'),
      'critical': ('faultReason', 'critical'), 'stale_source': ('sourceCarStateMonoTime', now - 30_000_001),
      'future_source': ('sourceCarStateMonoTime', now + 1)}[fault]
    change(sm, 'aolAxisState', lambda a: setattr(a, field, value))
  elif fault in ('native_request', 'native_allow', 'native_long'):
    native_change(sm, native, **{{'native_request': 'requestedLateral', 'native_allow': 'lateralAllowed',
      'native_long': 'longitudinalAllowed'}[fault]: True})
  elif fault == 'native_fault':
    native_change(sm, native, pandaInventory=(replace(native.pandaInventory[0], faults=1),))
  elif fault == 'native_stale':
    native_change(sm, native, validUntilMonoTime=now - 1)
  elif fault == 'native_inventory':
    native_change(sm, native, pandaSerial='other', pandaInventory=(replace(native.pandaInventory[0], hardwareSerial='other'),))
  elif fault in ('hard_event', 'user_off', 'soft_event'):
    change(sm, 'onroadEvents', lambda e: (setattr(e[0], 'name', 'controlsMismatch' if fault == 'hard_event' else
      'buttonCancel' if fault == 'user_off' else 'commIssue'), setattr(e[0],
      'immediateDisable' if fault == 'hard_event' else 'userDisable' if fault == 'user_off' else 'softDisable', True)))
  elif fault == 'failed':
    feedback.failed = True
  elif fault == 'no_history':
    feedback.healthy_feedback_ns = 0
  elif fault == 'new_event':
    sm.logMonoTime['onroadEvents'] += 1
  elif fault == 'no_warning':
    change(sm, 'onroadEvents', lambda e: setattr(e[1], 'name', 'steerOverride'))
  elif fault == 'no_pending':
    feedback.pending_event = 0
  elif fault == 'no_restriction':
    feedback.temporary_eps_event_ns = 0
  elif fault != 'off':
    raise AssertionError(fault)
  assert not retain_pending_restriction_recovery(feedback, sm, cp, state, sm['aolAxisState'], stamp, now,
    latched=fault != 'off', producer=PRODUCER)


@pytest.mark.parametrize('axis_first', (False, True))
@pytest.mark.parametrize('native_granted', (False, True))
def test_paused_subaru_event_join_tracks_reason_without_reanchoring_deadlines(axis_first, native_granted):
  from openpilot.starpilot.car.subaru.paused_intent import retain_paused_restriction
  cp, state, feedback, sm, native, stamp = paused_case()
  if native_granted:
    native_change(sm, native, requestedLateral=True, lateralAllowed=True)
  before = leases(feedback), feedback.signature
  assert retain_paused_restriction(feedback, sm, cp, state, sm['aolAxisState'], stamp, stamp,
    latched=True, producer=PRODUCER)
  assert feedback.temporary_eps_event_ns == stamp
  for age in (10_000_000, 12_000_000):
    if axis_first:
      fresh, fresh_native = sample(cp, stamp + age, stamp + age, 3, active=False,
        requested=native_granted, allowed=native_granted, event_stamp=stamp)
      change(fresh, 'aolAxisState', lambda a, _age=age: (setattr(a, 'faultEventMonoTime', stamp + _age), setattr(a, 'intentIntegrityEpoch', 0)))
      sm, native = fresh, fresh_native
    else:
      event = messaging.new_message('onroadEvents', 2, valid=True, logMonoTime=stamp + age)
      event.onroadEvents = [{'name': 'pcmDisable', 'userDisable': True}, {'name': 'steerTempUnavailableSilent', 'warning': True}]
      sm.messages['onroadEvents'] = event.as_reader()
      sm.logMonoTime['onroadEvents'] = stamp + age
    assert retain_paused_restriction(feedback, sm, cp, state, sm['aolAxisState'], sm.logMonoTime['aolAxisState'], stamp + age + 1_000_000,
      latched=True, producer=PRODUCER)
    assert feedback.pending_event == stamp + 10_000_000
    assert (leases(feedback), feedback.signature) == before
  now = stamp + 20_000_000
  matched, _ = sample(cp, now, now, 4, active=False, requested=native_granted, allowed=native_granted, event_stamp=now)
  change(matched, 'aolAxisState', lambda a: setattr(a, 'intentIntegrityEpoch', 0))
  assert retain_paused_restriction(feedback, matched, cp, state, matched['aolAxisState'], now, now,
    latched=True, producer=PRODUCER)
  assert feedback.pending_event == 0 and feedback.temporary_eps_event_ns == now
  assert (leases(feedback), feedback.signature) == before


def test_paused_subaru_brake_release_joins_only_its_accepted_eps_event():
  from openpilot.starpilot.car.subaru.paused_intent import retain_paused_restriction
  cp, state, feedback, sm, _, stamp = paused_case()
  assert retain_paused_restriction(feedback, sm, cp, state, sm['aolAxisState'], stamp, stamp,
    latched=True, producer=PRODUCER)
  assert feedback.subaru_eps_brake_event_ns == stamp
  state.brakePressed = False
  event = sm.messages['onroadEvents'].as_builder()
  event.onroadEvents = [{'name': 'pcmDisable', 'userDisable': True}, {'name': 'pedalPressed', 'userDisable': True},
    {'name': 'steerTempUnavailableSilent', 'warning': True}]
  sm.messages['onroadEvents'] = event.as_reader()
  assert retain_paused_restriction(feedback, sm, cp, state, sm['aolAxisState'], stamp, stamp,
    latched=True, producer=PRODUCER)
  feedback.subaru_eps_brake_event_ns = 0
  assert not retain_paused_restriction(feedback, sm, cp, state, sm['aolAxisState'], stamp, stamp,
    latched=True, producer=PRODUCER)


def test_recovery_brake_release_preserves_only_a_known_pending_eps_brake():
  from openpilot.starpilot.car.subaru.paused_intent import retain_pending_restriction_recovery
  cp, state, feedback, sm, _, now = recovery_case()
  state.brakePressed = False
  feedback.subaru_eps_brake_event_ns = feedback.temporary_eps_event_ns
  event = sm.messages['onroadEvents'].as_builder()
  event.onroadEvents = [{'name': 'pcmDisable', 'userDisable': True}, {'name': 'steerTempUnavailableSilent', 'warning': True},
    {'name': 'gasPressedOverride', 'overrideLongitudinal': True}, {'name': 'pedalPressed', 'userDisable': True}]
  sm.messages['onroadEvents'] = event.as_reader()
  before = leases(feedback)
  assert retain_pending_restriction_recovery(feedback, sm, cp, state, sm['aolAxisState'], sm.logMonoTime['aolAxisState'], now,
    latched=True, producer=PRODUCER)
  assert leases(feedback) == before


@pytest.mark.parametrize('previous_role', ('off', 'waiting', 'active'))
@pytest.mark.parametrize('current_role', ('off', 'waiting', 'active'))
@pytest.mark.parametrize('native_granted', (False, True))
@pytest.mark.parametrize('ever_active', (False, True))
@pytest.mark.parametrize('steering_pressed', (False, True))
@pytest.mark.parametrize('brake_pressed', (False, True))
def test_subaru_temporary_intent_depends_on_accepted_proof_not_actuation_phase(
    previous_role, current_role, native_granted, ever_active, steering_pressed, brake_pressed):
  from openpilot.starpilot.car.subaru.paused_intent import retain_paused_restriction
  cp, state, feedback, sm, native, stamp = paused_case()
  state.steeringPressed, state.brakePressed = steering_pressed, brake_pressed
  feedback.ever_lateral_active = ever_active
  previous = list(feedback.signature)
  previous[9], previous[11] = previous_role == 'active', previous_role != 'off'
  feedback.signature = tuple(previous)
  change(sm, 'aolAxisState', lambda a: (setattr(a, 'lateralActive', current_role == 'active'),
    setattr(a, 'desiredLateral', current_role != 'off'), setattr(a, 'mode', 'lateralOnly' if current_role == 'active' else 'off')))
  native_change(sm, native, requestedLateral=native_granted, lateralAllowed=native_granted)
  before = leases(feedback), feedback.signature, sm['aolAxisState'].to_dict()
  retained = retain_paused_restriction(feedback, sm, cp, state, sm['aolAxisState'], stamp, stamp,
    latched=True, producer=PRODUCER)
  assert retained == (current_role != 'active' or native_granted)
  assert (leases(feedback), feedback.signature, sm['aolAxisState'].to_dict()) == before


@pytest.mark.parametrize('brake_pressed', (False, True))
def test_stopped_source_proof_depends_on_zero_wheel_speed_not_brake(brake_pressed):
  sd, state, intent, stamp, feedback, _ = source_case()
  state.brakePressed = brake_pressed
  record_stopped_intent(sd, state, sd.sm.messages['aolAxisState'], stamp)
  proof = sd.aol_stopped_intent_proof
  assert proof is not None
  before = leases(feedback), feedback.signature, intent.validUntilMonoTime, sd.aol_axis_decision
  for age in (30_000_001, 35_000_000, 100_000_000, 190_000_000):
    assert retain_stopped_source(sd, state, intent, stamp, stamp + age)
    assert sd.aol_stopped_intent_proof is proof
    assert (leases(feedback), feedback.signature, intent.validUntilMonoTime, sd.aol_axis_decision) == before
  assert not retain_stopped_source(sd, state, intent, stamp, stamp + 200_000_001)


@pytest.mark.parametrize('axis_first', (False, True), ids=('event-first', 'axis-first'))
@pytest.mark.parametrize('hard_fault', (False, True), ids=('temporary', 'controls-mismatch'))
def test_subaru_paddle_eps_onset_preserves_only_the_off_intent(axis_first, hard_fault):
  cp, state, feedback, _, _, stamp = paused_case()
  state.gearShifter = 'manumatic'
  state.gasPressed = True
  now = stamp + 20_000_000
  earlier, later = int(feedback.signature[6]), stamp + 10_000_000
  sm, _ = sample(cp, now, now, 3, active=False, requested=False, allowed=False,
                 event_stamp=earlier if axis_first else later)
  change(sm, 'aolAxisState', lambda a: (setattr(a, 'faultEventMonoTime', later if axis_first else earlier),
                                       setattr(a, 'intentIntegrityEpoch', 0)))
  event = sm.messages['onroadEvents'].as_builder()
  event.onroadEvents = [{'name': 'pcmDisable', 'userDisable': True}, {'name': 'wrongGear', 'softDisable': True},
                       {'name': 'gasPressedOverride'}, {'name': 'steerOverride'}]
  if hard_fault:
    event.onroadEvents = [*event.onroadEvents, {'name': 'controlsMismatch', 'immediateDisable': True}]
  sm.messages['onroadEvents'] = event.as_reader()
  before = leases(feedback), feedback.healthy_feedback_ns, feedback.healthy_native_ns
  assert feedback.observe(sm, cp, state, now, latched=True, intent_producer_session=PRODUCER) == hard_fault
  if not hard_fault:
    assert feedback.pending_event == later
    assert (leases(feedback), feedback.healthy_feedback_ns, feedback.healthy_native_ns) == before


@pytest.mark.parametrize('case', ('fresh', 'expired', 'wrong_epoch', 'native_grant', 'active', 'main_off', 'permanent', 'cancel'))
def test_paddle_exit_eps_requires_fresh_matching_off_pause(case):
  from openpilot.starpilot.car.subaru.paused_intent import retain_paused_restriction
  cp, state, feedback, sm, native, stamp = paused_case()
  state.gasPressed = True
  feedback.subaru_paddle_off = stamp - (30_000_001 if case == 'expired' else 21_000_000), (PRODUCER, int(case == 'wrong_epoch'))
  if case == 'native_grant':
    native_change(sm, native, requestedLateral=True, lateralAllowed=True)
  elif case == 'active':
    change(sm, 'aolAxisState', lambda axis: setattr(axis, 'lateralActive', True))
  elif case == 'main_off':
    state.cruiseState.available = False
  elif case == 'permanent':
    state.steerFaultPermanent = True
  elif case == 'cancel':
    state.buttonEvents = [{'type': 'cancel', 'pressed': True}]
  before = leases(feedback)
  assert retain_paused_restriction(feedback, sm, cp, state, sm['aolAxisState'], stamp, stamp,
    latched=True, producer=PRODUCER) == (case == 'fresh')
  assert leases(feedback) == before


def denial_case(withdrawn, *, sig_src_offset_ms=0, sig_ack=True):
  """One manumatic entry, evaluated 22 ms after the entry carState.

  Road shape (2026-11-30, route 20): the entry carState is stamped src;
  the Panda denial is observed 4 ms later and the axis withdrawal publish
  5 ms later. The current axis sample carries a fresher carState (+18 ms)
  and the evaluation cycle is src + 22 ms.
  """
  cp, state, feedback = baseline()
  state.gearShifter = 'manumatic'
  src = NOW + 10_000_000
  sm, _ = sample(cp, src, src, 2, active=not withdrawn, requested=True, allowed=False,
                 event_stamp=src)
  a = sm.messages['aolAxisState'].aolAxisState
  stamp = src + 5_000_000
  feedback.signature = (str(a.sessionId), int(a.sequence), stamp, stamp, stamp + 30_000_000,
    str(a.faultReason), int(a.faultEventMonoTime), str(a.faultSessionId),
    src + sig_src_offset_ms, bool(a.lateralActive), bool(a.longitudinalActive),
    bool(a.desiredLateral), bool(a.desiredLongitudinal), sig_ack,
    str(a.intentProducerSessionId), int(a.intentIntegrityEpoch))
  feedback.subaru_paddle_denial = None
  denied = src + 4_000_000
  current = src + 18_000_000
  sm2, _ = sample(cp, current, denied, 3, active=False, requested=True, allowed=False,
                  event_stamp=current)
  return cp, state, feedback, sm2, denied, current, src + 22_000_000


def test_paddle_denial_joins_when_the_withdrawal_was_consumed_first():
  cp, state, feedback, sm, denied, stamp, now = denial_case(True)
  axis = sm.messages['aolAxisState'].aolAxisState
  assert retain_paddle_denial(feedback, sm, cp, state, axis, stamp, now,
                              latched=True, producer=PRODUCER)
  assert feedback.subaru_paddle_denial == (denied, PRODUCER, 1, True)


def test_paddle_denial_still_joins_an_active_previous_signature():
  cp, state, feedback, sm, denied, stamp, now = denial_case(False)
  axis = sm.messages['aolAxisState'].aolAxisState
  assert retain_paddle_denial(feedback, sm, cp, state, axis, stamp, now,
                              latched=True, producer=PRODUCER)
  assert feedback.subaru_paddle_denial == (denied, PRODUCER, 1, True)


def test_paddle_denial_rejects_the_withdrawn_signature_of_an_established_pause():
  # Same fresh publish stamp, but the OFF signature was sourced from a
  # carState half a second before the denial: not this pause's onset.
  cp, state, feedback, sm, denied, stamp, now = denial_case(True, sig_src_offset_ms=-500_000_000)
  axis = sm.messages['aolAxisState'].aolAxisState
  assert not retain_paddle_denial(feedback, sm, cp, state, axis, stamp, now,
                                  latched=True, producer=PRODUCER)
  assert feedback.subaru_paddle_denial is None


def test_paddle_denial_rejects_an_unacknowledged_withdrawn_signature():
  cp, state, feedback, sm, denied, stamp, now = denial_case(True, sig_ack=False)
  axis = sm.messages['aolAxisState'].aolAxisState
  assert not retain_paddle_denial(feedback, sm, cp, state, axis, stamp, now,
                                  latched=True, producer=PRODUCER)
  assert feedback.subaru_paddle_denial is None


@pytest.mark.parametrize('veto', ('none', 'expired', 'new_grant', 'denial', 'epoch', 'permanent', 'main_off',
                                  'cancel', 'long', 'active', 'mismatch', 'stale_native', 'inventory', 'timeout'))
def test_eps_withdrawal_keeps_intent_only_with_continuous_proof(veto):
  from openpilot.starpilot.car.subaru.paused_intent import retain_paused_restriction
  cp, state, feedback = baseline()
  state.steerFaultTemporary = True
  before = leases(feedback)
  onset = NOW + 10_000_000
  sm, _ = sample(cp, onset, onset, 2, event_stamp=onset)
  assert not feedback.observe(sm, cp, state, onset, latched=True, intent_producer_session=PRODUCER)
  now = onset + 10_000_000
  sm, native = sample(cp, now, now, 3, active=False, requested=False, allowed=False, event_stamp=now)
  change(sm, 'aolAxisState', lambda a: setattr(a, 'nativeAcknowledged', False))
  state.gasPressed = True
  if veto == 'expired':
    feedback.subaru_eps_withdrawal = now - 30_000_001, onset
  elif veto in ('new_grant', 'denial'):
    native_change(sm, native, requestedLateral=True, lateralAllowed=veto == 'new_grant')
  elif veto == 'epoch':
    change(sm, 'aolAxisState', lambda a: setattr(a, 'intentIntegrityEpoch', 2))
  elif veto == 'permanent':
    state.steerFaultPermanent = True
  elif veto == 'main_off':
    state.cruiseState.available = False
  elif veto == 'cancel':
    state.buttonEvents = [{'type': 'cancel', 'pressed': True}]
  elif veto in ('long', 'active'):
    change(sm, 'aolAxisState', lambda a: setattr(a, 'desiredLongitudinal' if veto == 'long' else 'lateralActive', True))
  elif veto == 'mismatch':
    change(sm, 'onroadEvents', lambda e: (setattr(e[0], 'name', 'controlsMismatch'), setattr(e[0], 'immediateDisable', True)))
  elif veto == 'stale_native':
    native_change(sm, native, validUntilMonoTime=now - 1)
  elif veto == 'inventory':
    native_change(sm, native, pandaSerial='other', pandaInventory=(replace(native.pandaInventory[0], hardwareSerial='other'),))
  elif veto == 'timeout':
    state.canTimeout = True
  assert retain_paused_restriction(feedback, sm, cp, state, sm['aolAxisState'], now, now,
    latched=True, producer=PRODUCER) == (veto == 'none')
  assert leases(feedback) == before


@pytest.mark.parametrize('veto', ('none', 'duplicate', 'old_source', 'late_event', 'request', 'no_pending'))
def test_event_first_eps_join_requires_fresh_off_successor(veto):
  from openpilot.starpilot.car.subaru.paused_intent import retain_paused_restriction
  cp, state, feedback = baseline()
  state.steerFaultTemporary = True
  before = leases(feedback)
  onset = NOW + 11_000_000
  pending = NOW + 21_000_000
  now = NOW + 42_000_000
  sm, _ = sample(cp, onset, onset, 2, event_stamp=onset)
  assert not feedback.observe(sm, cp, state, onset + 10_000_000, latched=True, intent_producer_session=PRODUCER)
  event = messaging.new_message('onroadEvents', 1, valid=True, logMonoTime=pending)
  event.onroadEvents = [{'name': 'steerTempUnavailable', 'softDisable': True}]
  sm.messages['onroadEvents'] = event.as_reader()
  sm.logMonoTime['onroadEvents'] = pending
  assert retain_paused_restriction(feedback, sm, cp, state, sm["aolAxisState"], onset, now - 10_000_000, latched=True, producer=PRODUCER)
  assert feedback.pending_event == pending
  successor, _ = sample(cp, now, now, 3, active=False, requested=False, allowed=False, event_stamp=pending)
  successor.messages['onroadEvents'] = event.as_reader()
  change(successor, 'aolAxisState', lambda a: setattr(a, 'nativeAcknowledged', False))
  if veto == 'duplicate':
    change(successor, 'aolAxisState', lambda a: setattr(a, 'sequence', 2))
  elif veto == 'old_source':
    change(successor, 'aolAxisState', lambda a: setattr(a, 'sourceCarStateMonoTime', pending - 1))
  elif veto == 'late_event':
    now = pending + 30_000_001
  elif veto == 'request':
    change(successor, 'aolAxisState', lambda a: setattr(a, 'desiredLateral', True))
  elif veto == 'no_pending':
    feedback.pending_event = 0
  assert retain_paused_restriction(feedback, successor, cp, state, successor['aolAxisState'], successor.logMonoTime['aolAxisState'],
    now, latched=True, producer=PRODUCER) == (veto == 'none')
  assert leases(feedback) == before


@pytest.mark.parametrize('gear', ('drive', 'manumatic'))
@pytest.mark.parametrize('ever_active', (False, True))
@pytest.mark.parametrize('brake_pressed', (False, True))
def test_legacy_2025_stopped_source_and_feedback_retention(gear, ever_active, brake_pressed):
  from opendbc.car.subaru.values import CAR
  sd, state, intent, stamp, feedback, _ = source_case(
    candidate=CAR.SUBARU_LEGACY_2025, ever_active=ever_active, gear=gear, brake=brake_pressed)
  proof = sd.aol_stopped_intent_proof
  before_source = leases(feedback), feedback.signature, intent.validUntilMonoTime, sd.aol_axis_decision
  for age in (30_000_001, 35_000_000, 100_000_000, 190_000_000):
    assert retain_stopped_source(sd, state, intent, stamp, stamp + age)
    assert sd.aol_stopped_intent_proof is proof
    assert (leases(feedback), feedback.signature, intent.validUntilMonoTime, sd.aol_axis_decision) == before_source
  assert not retain_stopped_source(sd, state, intent, stamp, stamp + 30_000_000)
  assert not retain_stopped_source(sd, state, intent, stamp, stamp + 200_000_001)

  before_fb = leases(feedback), feedback.signature, feedback.sequence
  now = stamp + 35_000_000
  sm, native = sample(sd.CP, now, now, 3 if ever_active else 2, active=False, requested=False, allowed=False, event_stamp=now)
  change(sm, 'aolAxisState', lambda a: (setattr(a, 'sourceCarStateMonoTime', 0),
    setattr(a, 'nativeAcknowledged', False), setattr(a, 'faultReason', 'availabilityPause'), setattr(a, 'intentIntegrityEpoch', 0)))
  change(sm, 'onroadEvents', lambda e: (setattr(e[0], 'name', 'commIssue'), setattr(e[0], 'userDisable', False), setattr(e[0], 'softDisable', True)))
  assert retain_stopped_source_feedback(feedback, sm, sd.CP, state, sm['aolAxisState'], now, now,
    latched=True, producer=PRODUCER)
  assert not feedback.observe(sm, sd.CP, state, now, latched=True, intent_producer_session=PRODUCER)
  assert (leases(feedback), feedback.signature, feedback.sequence) == before_fb
  assert not retain_stopped_source_feedback(feedback, sm, sd.CP, state, sm['aolAxisState'], now, stamp + 200_000_001,
    latched=True, producer=PRODUCER)
  assert not native.requestedLateral and not native.lateralAllowed
  state.standstill = state.brakePressed = False
  state.vEgo = state.vEgoRaw = 15.
  recover_ns = stamp + 195_000_000
  recovered, rec_native = sample(sd.CP, recover_ns, recover_ns, 4 if ever_active else 3, event_stamp=recover_ns)
  change(recovered, 'aolAxisState', lambda a: setattr(a, 'intentIntegrityEpoch', 0))
  assert not feedback.observe(recovered, sd.CP, state, recover_ns, latched=True, intent_producer_session=PRODUCER)
  assert not feedback.failed and rec_native.lateralAllowed


@pytest.mark.parametrize('fault', ('moving', 'wheel_speed', 'reverse', 'park', 'main_off', 'acc_on', 'gas',
  'can_invalid', 'timeout', 'eps', 'permanent', 'door', 'belt', 'cancel', 'native_request', 'native_allow',
  'native_fault', 'hard_event', 'user_off'))
def test_legacy_2025_cold_stopped_vetoes(fault):
  from opendbc.car.subaru.values import CAR
  sd, state, intent, stamp, feedback, native = source_case(
    candidate=CAR.SUBARU_LEGACY_2025, ever_active=False, gear='manumatic', brake=False)
  now = stamp + 35_000_000
  fb_sm, fb_native = sample(sd.CP, now, now, 2, active=False, requested=False, allowed=False, event_stamp=now)
  change(fb_sm, 'aolAxisState', lambda a: (setattr(a, 'sourceCarStateMonoTime', 0),
    setattr(a, 'nativeAcknowledged', False), setattr(a, 'faultReason', 'availabilityPause'), setattr(a, 'intentIntegrityEpoch', 0)))
  change(fb_sm, 'onroadEvents', lambda e: (setattr(e[0], 'name', 'commIssue'), setattr(e[0], 'userDisable', False), setattr(e[0], 'softDisable', True)))
  physical = {'moving': ('standstill', False), 'wheel_speed': ('vEgoRaw', 0.1), 'gas': ('gasPressed', True),
    'can_invalid': ('canValid', False), 'timeout': ('canTimeout', True), 'eps': ('steerFaultTemporary', True),
    'permanent': ('steerFaultPermanent', True), 'door': ('doorOpen', True), 'belt': ('seatbeltUnlatched', True)}
  if fault in physical:
    setattr(state, *physical[fault])
  elif fault in ('reverse', 'park'):
    state.gearShifter = fault
  elif fault == 'main_off':
    state.cruiseState.available = False
  elif fault == 'acc_on':
    state.cruiseState.enabled = True
  elif fault == 'cancel':
    state.buttonEvents = [{'type': 'cancel', 'pressed': True}]
  elif fault in ('native_request', 'native_allow'):
    field = 'requestedLateral' if fault == 'native_request' else 'lateralAllowed'
    native_change(sd.sm, native, **{field: True})
    native_change(fb_sm, fb_native, **{field: True})
  elif fault == 'native_fault':
    native_change(sd.sm, native, pandaInventory=(replace(native.pandaInventory[0], faults=1),))
    native_change(fb_sm, fb_native, pandaInventory=(replace(fb_native.pandaInventory[0], faults=1),))
  elif fault in ('hard_event', 'user_off'):
    for msg_sm in (sd.sm, fb_sm):
      change(msg_sm, 'onroadEvents', lambda e: (
        setattr(e[0], 'immediateDisable' if fault == 'hard_event' else 'userDisable', True),
        setattr(e[0], 'softDisable', False),
        setattr(e[0], 'name', 'controlsMismatch' if fault == 'hard_event' else 'buttonCancel')))
  else:
    raise AssertionError(fault)
  assert not retain_stopped_source(sd, state, intent, stamp, now)
  assert not retain_stopped_source_feedback(feedback, fb_sm, sd.CP, state, fb_sm['aolAxisState'], now, now,
    latched=True, producer=PRODUCER)


def test_stopped_state_and_cold_history_scope():
  from opendbc.car import gen_empty_fingerprint, structs
  from opendbc.car.subaru.interface import CarInterface
  from opendbc.car.subaru.values import CAR
  from openpilot.common.prefix import OpenpilotPrefix
  from openpilot.starpilot.aol.vehicle import policy_for
  from openpilot.starpilot.car.subaru.aol import retain_stopped_intent
  from openpilot.starpilot.car.subaru.paused_intent import stopped_state

  sd, state, intent, stamp, feedback, _ = source_case()
  state.gearShifter = 'manumatic'
  assert not stopped_state(sd.CP, state)

  sd_cold, cold_state, cold_intent, cold_stamp, cold_fb, _ = source_case()
  sd_cold.aol_ever_active = False
  cold_fb.ever_lateral_active = False
  sd_cold.aol_stopped_intent_proof = None
  record_stopped_intent(sd_cold, cold_state, sd_cold.sm.messages['aolAxisState'], cold_stamp)
  assert sd_cold.aol_stopped_intent_proof is None
  sd_cold.aol_stopped_intent_proof = sd.aol_stopped_intent_proof
  assert not retain_stopped_source(sd_cold, cold_state, cold_intent, cold_stamp, cold_stamp + 35_000_000)
  now = cold_stamp + 35_000_000
  sm, _ = sample(sd_cold.CP, now, now, 3, active=False, requested=False, allowed=False, event_stamp=now)
  change(sm, 'aolAxisState', lambda a: (setattr(a, 'sourceCarStateMonoTime', 0),
    setattr(a, 'nativeAcknowledged', False), setattr(a, 'faultReason', 'availabilityPause'), setattr(a, 'intentIntegrityEpoch', 0)))
  change(sm, 'onroadEvents', lambda e: (setattr(e[0], 'name', 'commIssue'), setattr(e[0], 'userDisable', False), setattr(e[0], 'softDisable', True)))
  assert not retain_stopped_source_feedback(cold_fb, sm, sd_cold.CP, cold_state, sm['aolAxisState'], now, now,
    latched=True, producer=PRODUCER)
  assert not retain_stopped_intent(cold_fb, sm, sd_cold.CP, cold_state, sm['aolAxisState'], now,
    latched=True, producer=PRODUCER, signature=cold_fb.signature)

  with OpenpilotPrefix():
    from opendbc.car.subaru.values import FROGGER_ANGLE_SIBLINGS
    for candidate in (CAR.SUBARU_OUTBACK_2023, CAR.SUBARU_ASCENT_2023):
      other_cp = CarInterface.get_params(candidate, gen_empty_fingerprint(), [], False, False, False)
      other_cp.alternativeExperience |= policy_for(other_cp).alternative_experience_addition
      other_state = structs.CarState(canValid=True, gearShifter='drive', vEgo=0., vEgoRaw=0., standstill=True, brakePressed=True)
      other_state.cruiseState.available = True
      assert not stopped_state(other_cp, other_state)
    for candidate in sorted(FROGGER_ANGLE_SIBLINGS | {CAR.SUBARU_LEGACY_2025}):
      sib_cp = CarInterface.get_params(candidate, gen_empty_fingerprint(), [], False, False, False)
      sib_cp.alternativeExperience |= policy_for(sib_cp).alternative_experience_addition
      sib_state = structs.CarState(canValid=True, gearShifter='drive', vEgo=0., vEgoRaw=0., standstill=True, brakePressed=True)
      sib_state.cruiseState.available = True
      assert stopped_state(sib_cp, sib_state)


@pytest.mark.parametrize('gear', ('drive', 'manumatic'))
def test_legacy_2025_selfdrived_expire_axis_source_cold_standstill(gear):
  from unittest.mock import patch
  from opendbc.car.subaru.values import CAR
  from openpilot.cereal import log
  from openpilot.selfdrive.selfdrived.events import ET, EventName, Events
  from openpilot.selfdrive.selfdrived.selfdrived import SelfdriveD
  from openpilot.selfdrive.selfdrived.state import StateMachine

  sd_stub, state, intent, stamp, _, _ = source_case(
    candidate=CAR.SUBARU_LEGACY_2025, ever_active=False, gear=gear, brake=False)
  sd = SelfdriveD.__new__(SelfdriveD)
  sd.CP = sd_stub.CP
  sd.sm = sd_stub.sm
  sd.events = Events()
  sd.events.add(EventName.pcmDisable)
  sd.state_machine = StateMachine()
  sd.state_machine.state = log.SelfdriveState.OpenpilotState.disabled
  sd.initialized = True
  sd.enabled = sd.active = False
  sd.aol_replay = True
  sd.axis_transport_required = True
  sd.aol_session_id = SESSION
  sd.aol_ever_active = False
  sd.aol_authority_lost = False
  sd.aol_fault_reason = 'none'
  sd.aol_last_intent = intent
  sd.aol_publication_retained_intent = None
  sd.aol_intent_companion = sd_stub.aol_intent_companion
  sd.aol_axis_decision = AxisDecision(native_acknowledged=True)
  sd.aol_car_state_log_ns = stamp
  sd.conditional_car_state_valid = True
  sd.aol_selected_pair_future = False
  sd.aol_step_input_proof = None
  sd.aol_published_input_proof = None
  sd.aol_availability_pause = None
  sd.aol_transport_pause = None
  sd.aol_ordinary_source_anchor = None
  sd.aol_stopped_intent_proof = sd_stub.aol_stopped_intent_proof

  with patch('openpilot.selfdrive.selfdrived.selfdrived.REPLAY', False):
    sd._expire_axis_source(state, stamp + 35_000_000)

  assert sd.aol_fault_reason == 'availabilityPause'
  assert sd.aol_publication_retained_intent is intent
  assert EventName.commIssue in sd.events.names
  assert EventName.controlsMismatch not in sd.events.names
  assert ET.IMMEDIATE_DISABLE not in sd.state_machine.current_alert_types
  assert not sd.aol_authority_lost
  assert sd.aol_axis_decision == AxisDecision()


def test_legacy_2025_stopped_source_feedback_handles_pending_and_cleared_event_race():
  from opendbc.car.subaru.values import CAR

  # 1. Pending race: aolAxisState (availabilityPause) arrives before onroadEvents, which still shows clean pcmDisable+pedalPressed.
  sd, state, intent, stamp, feedback, _ = source_case(
    candidate=CAR.SUBARU_LEGACY_2025, ever_active=False, gear='drive', brake=True)
  before = leases(feedback), feedback.signature, feedback.sequence
  now = stamp + 35_000_000
  sm_pending, _ = sample(sd.CP, now, now, 2, active=False, requested=False, allowed=False, event_stamp=stamp)
  change(sm_pending, 'aolAxisState', lambda a: (setattr(a, 'sourceCarStateMonoTime', 0),
    setattr(a, 'nativeAcknowledged', False), setattr(a, 'faultReason', 'availabilityPause'),
    setattr(a, 'faultEventMonoTime', now), setattr(a, 'intentIntegrityEpoch', 0)))
  ev = sm_pending.messages['onroadEvents'].as_builder()
  ev.onroadEvents = [{'name': 'pcmDisable', 'userDisable': True}, {'name': 'pedalPressed', 'userDisable': True}]
  sm_pending.messages['onroadEvents'] = ev.as_reader()
  assert retain_stopped_source_feedback(feedback, sm_pending, sd.CP, state, sm_pending['aolAxisState'], now, now,
    latched=True, producer=PRODUCER)
  assert not feedback.observe(sm_pending, sd.CP, state, now, latched=True, intent_producer_session=PRODUCER)
  assert feedback.retention_pending
  assert (leases(feedback), feedback.signature, feedback.sequence) == before

  # 2. Cleared 5 ms commIssue race: onroadEvents moved ahead to clean pcmDisable while axis.faultEventMonoTime == now.
  sm_cleared, _ = sample(sd.CP, now, now, 2, active=False, requested=False, allowed=False, event_stamp=now + 5_000_000)
  change(sm_cleared, 'aolAxisState', lambda a: (setattr(a, 'sourceCarStateMonoTime', 0),
    setattr(a, 'nativeAcknowledged', False), setattr(a, 'faultReason', 'availabilityPause'),
    setattr(a, 'faultEventMonoTime', now), setattr(a, 'intentIntegrityEpoch', 0)))
  assert retain_stopped_source_feedback(feedback, sm_cleared, sd.CP, state, sm_cleared['aolAxisState'], now, now + 5_000_000,
    latched=True, producer=PRODUCER)

  # 3. Fresh sourceCarStateMonoTime == now with faultReason='availabilityPause' and matched commIssue.
  sm_fresh, _ = sample(sd.CP, now, now, 2, active=False, requested=False, allowed=False, event_stamp=now)
  change(sm_fresh, 'aolAxisState', lambda a: (setattr(a, 'sourceCarStateMonoTime', now),
    setattr(a, 'nativeAcknowledged', False), setattr(a, 'faultReason', 'availabilityPause'),
    setattr(a, 'faultEventMonoTime', now), setattr(a, 'intentIntegrityEpoch', 0)))
  change(sm_fresh, 'onroadEvents', lambda e: (setattr(e[0], 'name', 'commIssue'), setattr(e[0], 'userDisable', False), setattr(e[0], 'softDisable', True)))
  assert retain_stopped_source_feedback(feedback, sm_fresh, sd.CP, state, sm_fresh['aolAxisState'], now, now,
    latched=True, producer=PRODUCER)

  # 4. Unmatched veto events (buttonCancel, controlsMismatch), unbraked pedalPressed, or expired 200ms bound must reject.
  sm_cancel, _ = sample(sd.CP, now, now, 2, active=False, requested=False, allowed=False, event_stamp=stamp)
  change(sm_cancel, 'aolAxisState', lambda a: (setattr(a, 'sourceCarStateMonoTime', 0),
    setattr(a, 'nativeAcknowledged', False), setattr(a, 'faultReason', 'availabilityPause'),
    setattr(a, 'faultEventMonoTime', now), setattr(a, 'intentIntegrityEpoch', 0)))
  change(sm_cancel, 'onroadEvents', lambda e: (setattr(e[0], 'name', 'buttonCancel'), setattr(e[0], 'userDisable', True)))
  assert not retain_stopped_source_feedback(feedback, sm_cancel, sd.CP, state, sm_cancel['aolAxisState'], now, now,
    latched=True, producer=PRODUCER)

  sm_hard, _ = sample(sd.CP, now, now, 2, active=False, requested=False, allowed=False, event_stamp=stamp)
  change(sm_hard, 'aolAxisState', lambda a: (setattr(a, 'sourceCarStateMonoTime', 0),
    setattr(a, 'nativeAcknowledged', False), setattr(a, 'faultReason', 'availabilityPause'),
    setattr(a, 'faultEventMonoTime', now), setattr(a, 'intentIntegrityEpoch', 0)))
  change(sm_hard, 'onroadEvents', lambda e: (setattr(e[0], 'name', 'controlsMismatch'), setattr(e[0], 'userDisable', False), setattr(e[0], 'immediateDisable', True)))
  assert not retain_stopped_source_feedback(feedback, sm_hard, sd.CP, state, sm_hard['aolAxisState'], now, now,
    latched=True, producer=PRODUCER)

  state.brakePressed = False
  assert not retain_stopped_source_feedback(feedback, sm_pending, sd.CP, state, sm_pending['aolAxisState'], now, now,
    latched=True, producer=PRODUCER)
  state.brakePressed = True
  assert not retain_stopped_source_feedback(feedback, sm_pending, sd.CP, state, sm_pending['aolAxisState'], now, stamp + 200_000_001,
    latched=True, producer=PRODUCER)
