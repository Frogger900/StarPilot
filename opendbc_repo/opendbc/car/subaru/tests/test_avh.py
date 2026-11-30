import pytest
from opendbc.car.subaru.avh import AVH_REQUEST, AVH_STATUS, INPUTS, AvhSources, AvhStartup, avh_request, checksum

def sample(address, counter):
  data = bytearray(8)
  data[1] = counter & 15
  if address == AVH_REQUEST:
    data[3], data[5], data[6] = 1, 0x80, 0x0E  # captured Legacy payload, not Outback constants
  elif address == 0x40:
    data[2:4] = (800).to_bytes(2, 'little')
  elif address == 0x48:
    data[3] = 4
  elif address == 0x174:
    data[2] = 8
  data[0] = checksum(address, data)
  return bytes(data)

def prepare(fast_counter_step=1):
  policy = AvhStartup()
  frames = {}
  for tick in range(101):
    now = 100 + tick / 10
    for address in INPUTS:
      if address != AVH_REQUEST or tick % 10 == 0:
        counter = tick // 10 if address == AVH_REQUEST else tick * (1 if address == AVH_STATUS else fast_counter_step)
        frames[address] = (now, sample(address, counter))
    sent = policy.update(now, frames, True, True, False)
    if tick < 100:
      assert sent == []
  assert sent == [avh_request(frames[AVH_REQUEST][1], 1)]
  return policy, frames

def test_captured_legacy_press_bytes():
  template = bytes.fromhex('5b0b000100800e00')
  assert avh_request(template, 1) == (0x6BB, bytes.fromhex('5e0c020100800e00'), 1)
  assert avh_request(template, 2) == (0x6BB, bytes.fromhex('5f0d020100800e00'), 1)
  assert avh_request(template, 3) == (0x6BB, bytes.fromhex('600e020100800e00'), 1)
  assert avh_request(template, 4) == (0x6BB, bytes.fromhex('610f020100800e00'), 1)
  wrap = sample(AVH_REQUEST, 15)
  assert avh_request(wrap, 1)[1][1] == 0
  assert avh_request(wrap, 2)[1][1] == 1
  assert avh_request(wrap, 3)[1][1] == 2
  assert avh_request(wrap, 4)[1][1] == 3

def test_four_frames_only_and_no_retry():
  policy, frames = prepare()
  assert policy.update(110.04, frames, True, True, False) == []
  assert policy.update(110.06, frames, True, True, False) == [avh_request(frames[AVH_REQUEST][1], 2)]
  assert policy.update(110.10, frames, True, True, False) == []
  assert policy.update(110.12, frames, True, True, False) == [avh_request(frames[AVH_REQUEST][1], 3)]
  assert policy.update(110.16, frames, True, True, False) == []
  assert policy.update(110.18, frames, True, True, False) == [avh_request(frames[AVH_REQUEST][1], 4)]
  assert policy.update(110.20, frames, True, True, False) == []
  assert policy.update(111, frames, True, True, False) == []

def test_controller_snapshots_may_skip_fast_can_samples():
  policy, frames = prepare(fast_counter_step=2)
  assert policy.update(110.06, frames, True, True, False) == [avh_request(frames[AVH_REQUEST][1], 2)]
  assert policy.update(110.12, frames, True, True, False) == [avh_request(frames[AVH_REQUEST][1], 3)]
  assert policy.update(110.18, frames, True, True, False) == [avh_request(frames[AVH_REQUEST][1], 4)]

@pytest.mark.parametrize('reason', ['late','new_template','manual','ack','moving','gas','gear','invalid','disabled','engaged','stale'])
def test_followup_aborts_permanently(reason):
  policy, frames = prepare()
  address, offset, value = {
    'manual': (AVH_REQUEST, 2, 1), 'ack': (AVH_STATUS, 5, 32),
    'moving': (0x13A, 2, 1), 'gas': (0x40, 4, 1), 'gear': (0x48, 3, 3),
    'new_template': (AVH_REQUEST, 1, 11),
  }.get(reason, (None, None, None))
  if address is not None:
    data = bytearray(frames[address][1])
    data[1] = (data[1] + 1) & 15
    data[offset] = value
    data[0] = checksum(address, data)
    frames[address] = (110.05, bytes(data))
  if reason == 'stale':
    frames[0x40] = (109, frames[0x40][1])
  now = 110.08 if reason == 'late' else 110.06
  assert policy.update(now, frames, reason != 'disabled', reason != 'invalid', reason == 'engaged') == []
  assert policy.done
  assert policy.update(111, frames, True, True, False) == []


def test_skips_state_change_and_50ms_burst_waits_for_steady_heartbeat():
  policy = AvhStartup()
  frames = {}
  counter = 0
  fast_counter = 0
  for tick in range(100):
    now = 100.0 + tick / 10
    fast_counter = tick
    for address in INPUTS:
      if address != AVH_REQUEST or tick % 10 == 0:
        if address == AVH_REQUEST:
          counter += 1
        c = counter if address == AVH_REQUEST else fast_counter
        frames[address] = (now, sample(address, c))
    assert policy.update(now, frames, True, True, False) == []

  # Event transition (byte 6 changes) -> 1st burst frame at 109.95s, then 50ms burst at 110.00, 110.05, 110.10 (10s met mid-burst).
  for offset, changed in ((109.95, True), (110.00, False), (110.05, False), (110.10, False)):
    counter += 1
    fast_counter += 1
    data = bytearray(sample(AVH_REQUEST, counter))
    data[6] = 0x0F if changed else 0x0E
    data[0] = checksum(AVH_REQUEST, data)
    frames[AVH_REQUEST] = (offset, bytes(data))
    for address in INPUTS:
      if address != AVH_REQUEST:
        frames[address] = (offset, sample(address, fast_counter))
    assert policy.update(offset, frames, True, True, False) == []
    assert not policy.done

  # Wait past 1.20s at 100ms ticks so configured/stable continuity stays intact, then send steady heartbeat at 111.30s.
  for tick in range(1, 12):
    now = 110.10 + tick * 0.10
    fast_counter += 1
    for address in INPUTS:
      if address != AVH_REQUEST:
        frames[address] = (now, sample(address, fast_counter))
    assert policy.update(now, frames, True, True, False) == []

  counter += 1
  fast_counter += 1
  for address in INPUTS:
    frames[address] = (111.30, sample(address, counter if address == AVH_REQUEST else fast_counter))
  assert policy.update(111.30, frames, True, True, False) == [avh_request(frames[AVH_REQUEST][1], 1)]
  assert policy.update(111.36, frames, True, True, False) == [avh_request(frames[AVH_REQUEST][1], 2)]
  assert policy.update(111.42, frames, True, True, False) == [avh_request(frames[AVH_REQUEST][1], 3)]
  assert policy.update(111.48, frames, True, True, False) == [avh_request(frames[AVH_REQUEST][1], 4)]
  assert policy.done


def test_fast_sensor_stall_and_counter_wrap_before_tx_recovers():
  policy = AvhStartup()
  frames = {}
  for tick in range(21):
    now = 100.0 + tick / 10
    for address in INPUTS:
      if address != AVH_REQUEST or tick % 10 == 0:
        counter = tick // 10 if address == AVH_REQUEST else tick
        frames[address] = (now, sample(address, counter))
    assert policy.update(now, frames, True, True, False) == []
  assert not policy.done and policy.stable_since == 101.0

  # 800ms stall: 0x40 wraps to the exact same 4-bit counter (20 & 15 == 4) with a new valid RPM (900).
  stall_0x40 = bytearray(sample(0x40, 20))
  stall_0x40[2:4] = (900).to_bytes(2, 'little')
  stall_0x40[0] = checksum(0x40, stall_0x40)
  for address in INPUTS:
    if address == 0x40:
      frames[address] = (102.8, bytes(stall_0x40))
    elif address != AVH_REQUEST:
      frames[address] = (102.8, sample(address, 28))
  assert policy.update(102.8, frames, True, True, False) == []
  assert not policy.done and policy.stable_since is None

  req_counter = 2
  for step in range(1, 73):
    now = round(102.8 + step * 0.1, 1)
    fast_counter = 28 + step
    for address in INPUTS:
      if address != AVH_REQUEST:
        frames[address] = (now, sample(address, fast_counter))
    if round((now - 102.0) * 10) % 10 == 0 and now >= 103.0:
      req_counter += 1
      frames[AVH_REQUEST] = (now, sample(AVH_REQUEST, req_counter))
    sent = policy.update(now, frames, True, True, False)
    if step < 72:
      assert sent == []
  assert sent == [avh_request(frames[AVH_REQUEST][1], 1)]
  assert policy.update(110.06, frames, True, True, False) == [avh_request(frames[AVH_REQUEST][1], 2)]
  assert policy.update(110.12, frames, True, True, False) == [avh_request(frames[AVH_REQUEST][1], 3)]
  assert policy.update(110.18, frames, True, True, False) == [avh_request(frames[AVH_REQUEST][1], 4)]
  assert policy.done


def test_stale_gap_mid_followup_aborts_permanently():
  policy, frames = prepare()
  frames[0x40] = (110.35, sample(0x40, 105))
  assert policy.update(110.35, frames, True, True, False) == []
  assert policy.done


def test_avh_sources_same_batch_counter_skip_recovers_and_disqualifier_still_blocks():
  source = AvhSources()
  for counter in (14, 15):
    stamp = 10_000_000_000 + counter * 10_000_000
    frames = [(address, sample(address, counter), 1) for address in INPUTS]
    source.observe([(stamp, frames)], boot_ns=stamp, mono_ns=stamp - 9_000_000_000)
  assert not source.blocked and source.fresh(1.15)

  # Same-packet 0x40 counter jump (15 -> 1) resets sequence without permanently blocking.
  skip_stamp = 10_170_000_000
  skip_frames = [(address, sample(address, 1 if address == 0x40 else 0), 1) for address in INPUTS]
  source.observe([(skip_stamp, skip_frames)], boot_ns=skip_stamp, mono_ns=skip_stamp - 9_000_000_000)
  assert not source.blocked
  assert not source.fresh(1.17)

  # Next consecutive 0x40 frame restores full freshness.
  next_stamp = 10_180_000_000
  next_frames = [(address, sample(address, 2 if address == 0x40 else 1), 1) for address in INPUTS]
  source.observe([(next_stamp, next_frames)], boot_ns=next_stamp, mono_ns=next_stamp - 9_000_000_000)
  assert not source.blocked
  assert source.fresh(1.18)

  # A disqualifying frame (gas > 0) inside a multi-frame batch must still block permanently
  # even if a subsequent frame in the same batch clears gas with a skipped counter.
  disq_source = AvhSources()
  disq_0x40 = bytearray(sample(0x40, 1))
  disq_0x40[4] = 1
  disq_0x40[0] = checksum(0x40, disq_0x40)
  batch = [
    (10_000_000_000, [(0x40, bytes(disq_0x40), 1)]),
    (10_000_000_000, [(0x40, sample(0x40, 3), 1)]),
  ]
  disq_source.observe(batch, boot_ns=10_020_000_000, mono_ns=1_020_000_000)
  assert disq_source.blocked
