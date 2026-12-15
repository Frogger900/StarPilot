from types import SimpleNamespace

import pytest

from opendbc.can import CANPacker, CANParser
from opendbc.car import Bus
from opendbc.car.gps import (CarGpsTracker, get_car_gps_config, parse_ford_can_gps, parse_subaru_can_gps,
                             parse_volkswagen_taos_can_gps, VOLKSWAGEN_TAOS_GPS_MESSAGES)
from opendbc.car.gm.values import CAR as GM_CAR, DBC as GM_DBC
from opendbc.car.ford.values import DBC as FORD_DBC
from opendbc.car.subaru.subarucan import subaru_checksum
from opendbc.car.subaru.values import CAR as SUBARU_CAR, DBC as SUBARU_DBC, SubaruFlags
from opendbc.car.volkswagen.values import CAR as VW_CAR, DBC as VW_DBC, VolkswagenFlags


VW_FRAMES = [(0x36F, bytes.fromhex('02688909e09da31d'), 0),
             (0x374, bytes.fromhex('02c0a83200000000'), 0),
             (0x378, bytes.fromhex('0221415290010000'), 0),
             (0x37B, bytes.fromhex('00d2496b7f4c0900'), 0)]


def config(brand, identity, flags=0):
  return SimpleNamespace(brand=brand, carFingerprint=identity, flags=flags)


def gm_tracker():
  owner = CarGpsTracker(config('gm', GM_CAR.CHEVROLET_BOLT_CC_2018_2021))
  parser = CANParser('gm_global_a_powertrain_generated', [('TCICOnStarGPSPosition', float('nan'))], 0)
  return owner, parser, CANPacker('gm_global_a_powertrain_generated')


def position(packer, lat=40., lon=-110.):
  return packer.make_can_msg('TCICOnStarGPSPosition', 0, {'GPSLatitude': lat * 3_600_000, 'GPSLongitude': lon * 3_600_000})


def subaru_position(packer, lat_deg=40, lat_min=3, lat_sec=15.2, lon_deg=77, lon_min=7, lon_sec=3.0,
                    status=6, lat_flag=0, counter=0):
  return packer.make_can_msg('Starlink_GPS', 0, {
    'GPS_Counter': counter,
    'GPS_Status': status,
    'GPS_Lon_Deg': lon_deg,
    'GPS_Lon_Min': lon_min,
    'GPS_Lon_Sec': lon_sec,
    'GPS_Lat_Flag': lat_flag,
    'GPS_Lat_Deg': lat_deg,
    'GPS_Lat_Min': lat_min,
    'GPS_Lat_Sec': lat_sec,
  })


@pytest.mark.parametrize('brand,mapping,dbcs', [('gm', GM_DBC, {'gm_global_a_powertrain_generated', 'cadillac_ct6_powertrain'}),
                                              ('ford', FORD_DBC, {'ford_lincoln_base_pt'}),
                                              ('subaru', SUBARU_DBC, {'subaru_global_2017_generated'}),
                                              ('volkswagen', VW_DBC, {'vw_mqb'})])
def test_candidates_are_exact_dbc_contracts(brand, mapping, dbcs):
  for identity, dbcs_by_bus in mapping.items():
    selected = get_car_gps_config(config(brand, identity))
    assert (selected is not None) == (dbcs_by_bus.get(Bus.pt) in dbcs)
    if selected is not None:
      # Actual DBC parser verifies every subscribed message exists, not just brand.
      parser = CANParser(dbcs_by_bus[Bus.pt], [(name, float('nan')) for name in selected.messages], 0)
      assert all(state.ignore_alive for state in parser.message_states.values())


@pytest.mark.parametrize('flags', [VolkswagenFlags.PQ, VolkswagenFlags.MLB, VolkswagenFlags.MEB])
def test_incompatible_vw_topology_excluded(flags):
  assert get_car_gps_config(config('volkswagen', VW_CAR.VOLKSWAGEN_TAOS_MK1, flags)) is None


@pytest.mark.parametrize('flags', [SubaruFlags.PREGLOBAL, SubaruFlags.D_PLATFORM])
def test_incompatible_subaru_topology_excluded(flags):
  assert get_car_gps_config(config('subaru', SUBARU_CAR.SUBARU_LEGACY_2025, flags)) is None


def test_optional_gps_does_not_create_car_health_dependency():
  owner, parser, packer = gm_tracker()
  for now in (1_000_000_000, 12_000_000_000):
    parser.update([(now, [(1, b'\x00', 0)])])
    owner.update(parser)
    assert parser.can_valid
    assert owner.get() is None
  parser.update([(13_000_000_000, [position(packer)])])
  owner.update(parser)
  assert owner.get()['hasFix']
  parser.update([(16_000_000_000, [(1, b'\x00', 0)])])
  owner.update(parser)
  assert parser.can_valid
  assert owner.get() is None


def test_gm_position_unknown_motion_and_fresh_coordinate_bearing():
  owner, parser, packer = gm_tracker()
  parser.update([(1_000_000_000, [position(packer)])])
  owner.update(parser, speed=10.)
  first = owner.get()
  assert first['latitude'] == pytest.approx(40.)
  assert first['longitude'] == pytest.approx(-110.)
  assert first['vNED'] == [0., 0., 0.]
  assert first['speedAccuracy'] == 100.
  assert first['verticalAccuracy'] == 500.
  parser.update([(2_000_000_000, [position(packer, lat=40.0001)])])
  owner.update(parser, speed=10.)
  assert owner.get()['vNED'] == pytest.approx([10., 0., 0.])
  parser.update([(3_000_000_000, [position(packer, lat=40.0002)])])
  owner.update(parser, speed=10., backward=True)
  assert owner.get()['speedAccuracy'] == 100.
  parser.update([(4_000_000_000, [position(packer, lat=0., lon=0.)])])
  owner.update(parser)
  assert not owner.get()['hasFix']


def test_tracker_requires_each_message_to_advance_and_expires():
  owner = CarGpsTracker(config('volkswagen', VW_CAR.VOLKSWAGEN_TAOS_MK1))
  parser = CANParser('vw_mqb', [(n, float('nan')) for n in VOLKSWAGEN_TAOS_GPS_MESSAGES], 0)
  parser.update([(1_000_000_000, VW_FRAMES)])
  owner.update(parser)
  assert owner.get()['hasFix']
  assert owner.get()['timestamp_nanos'] == 1_000_000_000
  parser.update([(2_000_000_000, VW_FRAMES[:1])])
  owner.update(parser)
  assert owner.get()['timestamp_nanos'] == 1_000_000_000
  parser.update([(3_600_000_000, VW_FRAMES[:1])])
  owner.update(parser)
  assert owner.get() is None
  parser.update([(4_000_000_000, VW_FRAMES[:2])])
  packer = CANPacker("vw_mqb")
  status = dict(parser.vl["GNSS_05"])
  status["GNSS_UTC_Zeit"] += 1
  newer_status = packer.make_can_msg("GNSS_05", 0, status)
  parser.update([(4_200_000_000, [VW_FRAMES[2], newer_status])])
  owner.update(parser)
  assert owner.get()['hasFix']
  assert owner.get()['timestamp_nanos'] == 4_000_000_000
  parser.update([(3_000_000_000, VW_FRAMES)])
  owner.update(parser)
  assert owner.get() is None


def test_vw_original_hemisphere_and_packet_validation():
  parser = CANParser('vw_mqb', [(n, float('nan')) for n in VOLKSWAGEN_TAOS_GPS_MESSAGES], 0)
  parser.update([(1_000_000_000, VW_FRAMES)])
  values = [dict(parser.vl[n]) for n in VOLKSWAGEN_TAOS_GPS_MESSAGES]
  assert parse_volkswagen_taos_can_gps(*values)['hasFix']
  values[0]['GNSS_LongitudeWest'] = 0
  assert not parse_volkswagen_taos_can_gps(*values)['hasFix']
  values[1]['GNSS_Nachrichtenpaket_ID2'] = 1
  assert parse_volkswagen_taos_can_gps(*values) is None


def test_ford_no_fix_or_unknown_motion_does_not_become_velocity():
  nav1 = {'GpsHsphLattSth_D_Actl': 2, 'GpsHsphLongEast_D_Actl': 2, 'GPS_Latitude_Degrees': 40.,
          'GPS_Longitude_Degrees': 110., 'GPS_Latitude_Minutes': 0., 'GPS_Latitude_Min_dec': 0.,
          'GPS_Longitude_Minutes': 0., 'GPS_Longitude_Min_dec': 0.}
  nav2 = {'GpsUtcYr_No_Actl': 2026, 'GpsUtcMnth_No_Actl': 10, 'GpsUtcDay_No_Actl': 6,
          'GPS_UTC_hours': 12, 'GPS_UTC_minutes': 0, 'GPS_UTC_seconds': 0, 'Gps_B_Falt': 0}
  nav3 = {'GPS_dimension': 2, 'GPS_Speed': 10., 'GPS_Heading': 90., 'GPS_Vdop': 1., 'GPS_Hdop': 1.,
          'GPS_Sat_num_in_view': 8, 'GPS_MSL_altitude': 100.}
  assert parse_ford_can_gps(nav1, nav2, nav3)['hasFix']
  nav2['Gps_B_Falt'] = 1
  no_fix = parse_ford_can_gps(nav1, nav2, nav3)
  assert not no_fix['hasFix']
  assert no_fix['vNED'] == [0., 0., 0.]
  assert no_fix['speedAccuracy'] == 100.
  nav2['Gps_B_Falt'] = 0
  nav3['GPS_Speed'] = 255.
  assert parse_ford_can_gps(nav1, nav2, nav3)['speedAccuracy'] == 100.


@pytest.mark.parametrize('brand', ['gm', 'ford', 'subaru', 'volkswagen'])
def test_actual_carstate_optional_parser_hook(brand):
  from opendbc.car.gm.carstate import CarState as GmState
  from opendbc.car.gm.interface import CarInterface as GmInterface
  from opendbc.car.ford.carstate import CarState as FordState
  from opendbc.car.ford.interface import CarInterface as FordInterface
  from opendbc.car.ford.values import CAR as FORD_CAR
  from opendbc.car.subaru.carstate import CarState as SubaruState
  from opendbc.car.subaru.interface import CarInterface as SubaruInterface
  from opendbc.car.volkswagen.carstate import CarState as VwState
  from opendbc.car.volkswagen.interface import CarInterface as VwInterface

  interface, state_class, identity = {
    'gm': (GmInterface, GmState, GM_CAR.CHEVROLET_BOLT_CC_2018_2021),
    'ford': (FordInterface, FordState, FORD_CAR.FORD_MUSTANG_MACH_E_MK1),
    'subaru': (SubaruInterface, SubaruState, SUBARU_CAR.SUBARU_LEGACY_2025),
    'volkswagen': (VwInterface, VwState, VW_CAR.VOLKSWAGEN_TAOS_MK1),
  }[brand]
  cp = interface.get_non_essential_params(identity)
  state = state_class(cp)
  parsers = state.get_can_parsers(cp)
  pt = parsers[Bus.pt]
  gps_config = get_car_gps_config(cp)
  assert gps_config is not None
  assert state.car_gps_supported
  assert state.get_car_gps() is None
  for name in gps_config.messages:
    message = pt.dbc.name_to_msg[name]
    assert message.size == 8
    assert pt.message_states[message.address].ignore_alive
  packer = CANPacker(pt.dbc.name)
  if brand == 'gm':
    frames = [position(packer)]
  elif brand == 'subaru':
    frames = [subaru_position(packer)]
  elif brand == 'volkswagen':
    frames = VW_FRAMES
  else:
    frames = [packer.make_can_msg('APIMGPS_Data_Nav_1_FD1', 0,
              {'GpsHsphLattSth_D_Actl': 2, 'GpsHsphLongEast_D_Actl': 2,
               'GPS_Latitude_Degrees': 40, 'GPS_Longitude_Degrees': 110}),
              packer.make_can_msg('APIMGPS_Data_Nav_2_FD1', 0,
              {'GpsUtcYr_No_Actl': 2026, 'GpsUtcMnth_No_Actl': 10, 'GpsUtcDay_No_Actl': 6}),
              packer.make_can_msg('APIMGPS_Data_Nav_3_FD1', 0, {'GPS_dimension': 2, 'GPS_Sat_num_in_view': 8})]
  frames = [(a, d, pt.bus) for a, d, _ in frames]
  pt.update([(1_000_000_000, frames)])
  state.update(parsers)
  assert state.get_car_gps()['hasFix']
  assert state.get_car_gps()['timestamp_nanos'] == 1_000_000_000


def test_wrong_bus_cannot_create_gps_fix():
  owner, parser, packer = gm_tracker()
  frame = position(packer)
  parser.update([(1_000_000_000, [(frame[0], frame[1], 2)])])
  owner.update(parser)
  assert owner.get() is None


def test_actual_gm_reverse_then_forward_gps_motion():
  from opendbc.car import structs
  from opendbc.car.gm.carstate import CarState
  from opendbc.car.gm.interface import CarInterface

  cp = CarInterface.get_non_essential_params(GM_CAR.CHEVROLET_BOLT_CC_2018_2021)
  state = CarState(cp)
  parsers = state.get_can_parsers(cp)
  pt = parsers[Bus.pt]
  packer = CANPacker(pt.dbc.name)
  for tick in range(120):
    # Reverse gear and reverse wheel travel independently suppress motion estimates.
    gear = 2 if tick < 20 else 4
    direction = 2 if tick < 40 else 1
    frames = [position(packer, lat=40. + tick * .00002),
              packer.make_can_msg('ECMPRDNL2', pt.bus, {'PRNDL2': gear}),
              packer.make_can_msg('EBCMWheelSpdFront', pt.bus, {'FLWheelSpd': 36., 'FRWheelSpd': 36.}),
              packer.make_can_msg('EBCMWheelSpdRear', pt.bus,
                                  {'RLWheelSpd': 36., 'RRWheelSpd': 36., 'RLWheelDir': direction, 'RRWheelDir': direction})]
    pt.update([(1_000_000_000 + tick * 10_000_000, frames)])
    observed = state.update(parsers)
    sample = state.get_car_gps()
    assert sample['hasFix']
    assert observed.gearShifter == (structs.CarState.GearShifter.reverse if gear == 2 else structs.CarState.GearShifter.drive)
    if tick < 40:
      assert sample['speedAccuracy'] == 100.
      assert sample['bearingAccuracyDeg'] == 180.
      assert sample['vNED'] == [0., 0., 0.]
  assert observed.vEgo > 1.
  assert sample['speed'] == observed.vEgo
  assert sample['bearingAccuracyDeg'] == 10.
  assert sample['vNED'][0] > 1.


def test_vw_repeated_or_older_utc_cannot_renew_position():
  owner = CarGpsTracker(config('volkswagen', VW_CAR.VOLKSWAGEN_TAOS_MK1))
  parser = CANParser('vw_mqb', [(n, float('nan')) for n in VOLKSWAGEN_TAOS_GPS_MESSAGES], 0)
  packer = CANPacker('vw_mqb')
  parser.update([(1_000_000_000, VW_FRAMES)])
  owner.update(parser)
  original_utc = owner.get()['unixTimestampMillis'] // 1000
  status = dict(parser.vl['GNSS_05'])

  def observe(now, utc, valid=True):
    status['GNSS_UTC_Zeit'] = utc
    status['GNSS_Empfaenger_Status'] = 1 if valid else 0
    frames = [*VW_FRAMES[:3], packer.make_can_msg('GNSS_05', 0, status)]
    parser.update([(now, frames)])
    owner.update(parser)

  observe(2_000_000_000, original_utc)
  assert owner.get()['timestamp_nanos'] == 1_000_000_000
  observe(3_000_000_000, original_utc - 1)
  assert owner.get()['timestamp_nanos'] == 1_000_000_000
  observe(4_000_000_000, original_utc)
  assert owner.get() is None
  observe(5_000_000_000, original_utc + 1)
  assert owner.get()['timestamp_nanos'] == 5_000_000_000
  observe(6_000_000_000, original_utc + 1, valid=False)
  assert not owner.get()['hasFix']
  observe(7_000_000_000, original_utc + 1)
  assert not owner.get()['hasFix']
  observe(9_000_000_000, original_utc + 1)
  assert owner.get() is None
  observe(10_000_000_000, original_utc + 2)
  assert owner.get()['hasFix']
  assert owner.get()['timestamp_nanos'] == 10_000_000_000


def test_subaru_starlink_gps_decode_na_gating_and_status6():
  owner = CarGpsTracker(config('subaru', SUBARU_CAR.SUBARU_LEGACY_2025))
  parser = CANParser('subaru_global_2017_generated', [('Starlink_GPS', float('nan'))], 0)
  packer = CANPacker('subaru_global_2017_generated')

  # Valid status=6 (6.0 m) and live status=5 (20.0 m), lat_flag=0 in North America -> hasFix=True and exact DMS decode.
  msg = subaru_position(packer, status=6, counter=3)
  assert msg[1][0] == subaru_checksum(0x6BC, None, bytearray(msg[1]))
  parser.update([(1_000_000_000, [msg])])
  owner.update(parser)
  sample = owner.get()
  assert sample is not None and sample['hasFix']
  assert sample['horizontalAccuracy'] == 6.0
  assert sample['latitude'] == pytest.approx(40.0 + 3.0 / 60.0 + 15.2 / 3600.0)
  assert sample['longitude'] == pytest.approx(-(77.0 + 7.0 / 60.0 + 3.0 / 3600.0))

  vals5 = {
    'GPS_Status': 5, 'GPS_Lat_Flag': 0,
    'GPS_Lat_Deg': 40.0, 'GPS_Lat_Min': 3.0, 'GPS_Lat_Sec': 15.2,
    'GPS_Lon_Deg': 77.0, 'GPS_Lon_Min': 7.0, 'GPS_Lon_Sec': 3.0,
  }
  sample5 = parse_subaru_can_gps(vals5)
  assert sample5 is not None and sample5['hasFix']
  assert sample5['horizontalAccuracy'] == 20.0
  assert sample5['latitude'] == pytest.approx(40.0 + 3.0 / 60.0 + 15.2 / 3600.0)
  assert sample5['longitude'] == pytest.approx(-(77.0 + 7.0 / 60.0 + 3.0 / 3600.0))

  # Status not in (5, 6), lat_flag != 0, or outside NA -> hasFix=False.
  for bad_kwargs in (
    {'status': 0},
    {'status': 1},
    {'status': 4},
    {'status': 7},
    {'status': 9},
    {'status': 5, 'lat_flag': 1},
    {'status': 5, 'lat_deg': 10, 'lon_deg': 77},
    {'lat_flag': 1},
    {'lat_deg': 10, 'lon_deg': 77},
    {'lat_deg': 40, 'lon_deg': 10},
  ):
    vals = {
      'GPS_Status': 6, 'GPS_Lat_Flag': 0,
      'GPS_Lat_Deg': 40.0, 'GPS_Lat_Min': 3.0, 'GPS_Lat_Sec': 15.2,
      'GPS_Lon_Deg': 77.0, 'GPS_Lon_Min': 7.0, 'GPS_Lon_Sec': 3.0,
    }
    remap = {'status': 'GPS_Status', 'lat_flag': 'GPS_Lat_Flag', 'lat_deg': 'GPS_Lat_Deg', 'lon_deg': 'GPS_Lon_Deg'}
    for k, v in bad_kwargs.items():
      vals[remap[k]] = v
    decoded = parse_subaru_can_gps(vals)
    assert decoded is not None and not decoded['hasFix'], bad_kwargs
    assert decoded['latitude'] == 0.0 and decoded['longitude'] == 0.0

  # Frozen/jumping GPS_Counter must never invalidate parser.can_valid; bad checksum is silently dropped.
  for tick in range(10):
    parser.update([(2_000_000_000 + tick * 1_000_000_000, [subaru_position(packer, counter=0)])])
    owner.update(parser)
    assert parser.can_valid
    assert owner.get()['hasFix']

  bad_addr, bad_dat, bad_bus = subaru_position(packer, status=6, lat_deg=50, counter=1)
  tampered = bytes([bad_dat[0] ^ 0xFF]) + bad_dat[1:]
  parser.update([(12_000_000_000, [(bad_addr, tampered, bad_bus)])])
  owner.update(parser)
  assert parser.can_valid
  assert owner.get()['latitude'] == pytest.approx(40.0 + 3.0 / 60.0 + 15.2 / 3600.0)


def test_actual_subaru_reverse_then_forward_gps_motion():
  from opendbc.car import structs
  from opendbc.car.subaru.carstate import CarState
  from opendbc.car.subaru.interface import CarInterface

  cp = CarInterface.get_non_essential_params(SUBARU_CAR.SUBARU_LEGACY_2025)
  state = CarState(cp)
  parsers = state.get_can_parsers(cp)
  state.update(parsers)
  pt, alt, cam = parsers[Bus.pt], parsers[Bus.alt], parsers[Bus.cam]
  packer = CANPacker(pt.dbc.name)

  for tick in range(40):
    ts = 1_000_000_000 + tick * 100_000_000
    gear = 3 if tick < 10 else 121
    # Advance ~2.2 m northward each step (0.00002 deg ~= 0.072 arcsec = 0.0 sec change step * 10 frames).
    lat_sec = (15.0 + tick * 0.2) % 60.0
    lat_min = 3 + int((15.0 + tick * 0.2) // 60.0)
    pt_frames = [
      subaru_position(packer, lat_deg=40, lat_min=lat_min, lat_sec=lat_sec, status=6, counter=tick % 16),
      packer.make_can_msg('Transmission', pt.bus, {'Gear': gear, 'COUNTER': tick % 16}),
    ]
    alt_frames = [
      packer.make_can_msg('Wheel_Speeds', alt.bus, {'FL': 36.0, 'FR': 36.0, 'RL': 36.0, 'RR': 36.0, 'COUNTER': tick % 16}),
    ]
    cam_frames = [
      packer.make_can_msg('ES_DashStatus', cam.bus, {'Cruise_On': 1, 'COUNTER': tick % 16}),
    ]
    pt.update([(ts, pt_frames)])
    alt.update([(ts, alt_frames)])
    cam.update([(ts, cam_frames)])
    observed = state.update(parsers)
    sample = state.get_car_gps()
    assert sample is not None and sample['hasFix']
    if tick < 10:
      assert observed.gearShifter == structs.CarState.GearShifter.reverse
      assert sample['speedAccuracy'] == 100.
      assert sample['bearingAccuracyDeg'] == 180.
      assert sample['vNED'] == [0., 0., 0.]
  assert observed.gearShifter == structs.CarState.GearShifter.drive
  assert observed.vEgo > 1.
  assert sample['speed'] == pytest.approx(observed.vEgo)
  assert sample['bearingAccuracyDeg'] == 10.
  assert sample['vNED'][0] > 1.
