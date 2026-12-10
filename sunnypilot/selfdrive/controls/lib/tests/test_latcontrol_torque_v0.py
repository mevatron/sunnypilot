import math

import pytest

from cereal import car, log
from opendbc.car.car_helpers import interfaces
from opendbc.car.toyota.values import CAR as TOYOTA
from opendbc.car.vehicle_model import VehicleModel

from openpilot.common.constants import CV
from openpilot.common.mock.generators import generate_livePose
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.car.helpers import convert_to_capnp
from openpilot.selfdrive.locationd.helpers import Pose
from openpilot.sunnypilot.selfdrive.car import interfaces as sunnypilot_interfaces
from openpilot.sunnypilot.selfdrive.controls.lib.latcontrol_torque_v0 import LatControlTorque


def create_controller(car_name=TOYOTA.TOYOTA_SIENNA):
  car_interface = interfaces[car_name]
  CP = car_interface.get_non_essential_params(car_name)
  CP_SP = car_interface.get_non_essential_params_sp(CP, car_name)
  CI = car_interface(CP, CP_SP)
  sunnypilot_interfaces.setup_interfaces(CI)
  controller = LatControlTorque(CP.as_reader(), convert_to_capnp(CP_SP).as_reader(), CI, DT_CTRL)
  return controller, VehicleModel(CP)


def update_controller(controller, VM, speed, desired_lateral_accel, active=True, steering_angle_deg=0.0):
  CS = car.CarState.new_message()
  CS.vEgo = speed
  CS.steeringAngleDeg = steering_angle_deg
  params = log.LiveParametersData.new_message()
  pose = Pose.from_live_pose(generate_livePose().livePose)
  desired_curvature = desired_lateral_accel / speed ** 2
  return controller.update(active, CS, VM, params, False, desired_curvature, pose, False, 0.2)


def test_strongly_attenuates_one_hz_straight_road_demand_at_70_mph():
  controller, VM = create_controller()
  speed = 70 * CV.MPH_TO_MS
  raw, filtered = [], []

  for frame in range(1200):
    desired_lateral_accel = 0.08 * math.sin(2 * math.pi * frame * DT_CTRL)
    _, _, state = update_controller(controller, VM, speed, desired_lateral_accel)
    if frame >= 200:
      raw.append(desired_lateral_accel)
      filtered.append(state.desiredLateralAccel)

  raw_rms = math.sqrt(sum(value ** 2 for value in raw) / len(raw))
  filtered_rms = math.sqrt(sum(value ** 2 for value in filtered) / len(filtered))

  assert filtered_rms / raw_rms < 0.35


def test_adds_rate_damping_to_high_speed_straight_road_motion():
  controller, VM = create_controller()
  speed = 70 * CV.MPH_TO_MS

  for _ in range(50):
    update_controller(controller, VM, speed, 0.0)

  _, _, state = update_controller(controller, VM, speed, 0.0, steering_angle_deg=0.1)

  assert state.d > 0.0


def test_does_not_add_rate_damping_kick_on_reengagement():
  controller, VM = create_controller()
  speed = 80 * CV.MPH_TO_MS

  update_controller(controller, VM, speed, 0.0, active=False, steering_angle_deg=0.1)
  _, _, state = update_controller(controller, VM, speed, 0.0, steering_angle_deg=0.1)

  assert state.d == 0.0


@pytest.mark.parametrize("desired_lateral_accel", [0.0, 0.4])
def test_bypasses_rate_damping_below_activation_speed(desired_lateral_accel):
  controller, VM = create_controller()
  speed = 64 * CV.MPH_TO_MS

  for _ in range(50):
    update_controller(controller, VM, speed, desired_lateral_accel)

  _, _, state = update_controller(controller, VM, speed, desired_lateral_accel, steering_angle_deg=0.1)

  assert state.d == 0.0


@pytest.mark.parametrize("desired_lateral_accel", [0.0, 0.4])
def test_does_not_add_rate_damping_to_other_toyota_platforms(desired_lateral_accel):
  controller, VM = create_controller(TOYOTA.TOYOTA_COROLLA_TSS2)
  speed = 80 * CV.MPH_TO_MS

  for _ in range(50):
    update_controller(controller, VM, speed, desired_lateral_accel)

  _, _, state = update_controller(controller, VM, speed, desired_lateral_accel, steering_angle_deg=0.1)

  assert state.d == 0.0


def test_adds_limited_rate_damping_on_steady_high_speed_curves():
  speed = 80 * CV.MPH_TO_MS
  damping = []

  for request in (0.0, 0.4):
    controller, VM = create_controller()
    for _ in range(50):
      update_controller(controller, VM, speed, request)

    _, _, state = update_controller(controller, VM, speed, request, steering_angle_deg=0.1)
    assert state.desiredLateralAccel == pytest.approx(request)
    damping.append(state.d)

  straight_damping, curve_damping = damping
  assert 0.0 < curve_damping < straight_damping


@pytest.mark.parametrize("before,after", [(0.05, 0.4), (0.5, 0.3)])
def test_does_not_add_rate_damping_during_a_change_in_requested_turn(before, after):
  controller, VM = create_controller()
  speed = 80 * CV.MPH_TO_MS
  for _ in range(50):
    update_controller(controller, VM, speed, before)

  _, _, state = update_controller(controller, VM, speed, after, steering_angle_deg=0.1)

  assert state.desiredLateralAccel == pytest.approx(after)
  assert state.d == 0.0


def test_preserves_high_speed_curve_tracking():
  controller, VM = create_controller()
  speed = 80 * CV.MPH_TO_MS

  for _ in range(200):
    update_controller(controller, VM, speed, 0.5)

  _, _, state = update_controller(controller, VM, speed, 0.4)

  assert state.desiredLateralAccel == pytest.approx(0.4)


def test_bypasses_damping_immediately_on_curve_entry():
  controller, VM = create_controller()
  speed = 80 * CV.MPH_TO_MS

  for _ in range(50):
    update_controller(controller, VM, speed, 0.05)

  _, _, state = update_controller(controller, VM, speed, 0.25)

  assert state.desiredLateralAccel == pytest.approx(0.25)


@pytest.mark.parametrize("sign", [-1, 1])
def test_curve_bypass_has_no_large_setpoint_step_at_cutoff(sign):
  controller, VM = create_controller()
  speed = 80 * CV.MPH_TO_MS

  for _ in range(50):
    update_controller(controller, VM, speed, sign * 0.05)

  targets = []
  for request in (0.249, 0.25, 0.249):
    _, _, state = update_controller(controller, VM, speed, sign * request)
    targets.append(state.desiredLateralAccel)

  assert targets[1] == pytest.approx(sign * 0.25)
  assert max(abs(a - b) for a, b in zip(targets, targets[1:], strict=False)) < 0.003


def test_discards_stale_curvature_history_while_inactive():
  controller, VM = create_controller()
  speed = 80 * CV.MPH_TO_MS

  for _ in range(50):
    update_controller(controller, VM, speed, 0.05)

  update_controller(controller, VM, speed, -0.05, active=False)
  _, _, state = update_controller(controller, VM, speed, -0.05)

  assert state.desiredLateralAccel == pytest.approx(-0.05)


def test_preserves_sienna_behavior_below_activation_speed():
  controller, VM = create_controller()
  speed = 64 * CV.MPH_TO_MS

  for desired_lateral_accel in [0.05, -0.05] * 10:
    _, _, state = update_controller(controller, VM, speed, desired_lateral_accel)
    assert state.desiredLateralAccel == pytest.approx(desired_lateral_accel)


def test_partially_softens_straight_road_demand_within_activation_ramp():
  controller, VM = create_controller()
  speed = 67.5 * CV.MPH_TO_MS

  for _ in range(500):
    update_controller(controller, VM, speed, 0.05)

  _, _, state = update_controller(controller, VM, speed, -0.05)

  assert state.desiredLateralAccel == pytest.approx(-0.00098, abs=1e-4)


def test_does_not_change_other_toyota_platforms():
  controller, VM = create_controller(TOYOTA.TOYOTA_COROLLA_TSS2)
  speed = 80 * CV.MPH_TO_MS

  for _ in range(50):
    update_controller(controller, VM, speed, 0.05)

  _, _, state = update_controller(controller, VM, speed, -0.05)
  assert state.desiredLateralAccel == pytest.approx(-0.05)
