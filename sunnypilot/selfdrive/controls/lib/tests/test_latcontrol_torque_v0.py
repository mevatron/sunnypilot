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


def update_controller(controller, VM, speed, desired_lateral_accel, active=True):
  CS = car.CarState.new_message()
  CS.vEgo = speed
  params = log.LiveParametersData.new_message()
  pose = Pose.from_live_pose(generate_livePose().livePose)
  desired_curvature = desired_lateral_accel / speed ** 2
  return controller.update(active, CS, VM, params, False, desired_curvature, pose, False, 0.2)


def test_softens_high_speed_straight_road_curvature_reversal():
  controller, VM = create_controller()
  speed = 80 * CV.MPH_TO_MS

  for _ in range(50):
    update_controller(controller, VM, speed, 0.05)

  _, _, state = update_controller(controller, VM, speed, -0.05)

  assert state.desiredLateralAccel == pytest.approx(0.016667, abs=1e-6)


def test_reduces_high_speed_step_response_with_upstream_gains():
  controller, VM = create_controller()
  speed = 80 * CV.MPH_TO_MS

  output_torque, _, _ = update_controller(controller, VM, speed, 0.2)

  assert output_torque == pytest.approx(-0.306867, abs=1e-6)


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
  speed = 69 * CV.MPH_TO_MS

  for desired_lateral_accel in [0.05, -0.05] * 10:
    _, _, state = update_controller(controller, VM, speed, desired_lateral_accel)
    assert state.desiredLateralAccel == pytest.approx(desired_lateral_accel)


def test_does_not_change_other_toyota_platforms():
  controller, VM = create_controller(TOYOTA.TOYOTA_COROLLA_TSS2)
  speed = 80 * CV.MPH_TO_MS

  for _ in range(50):
    update_controller(controller, VM, speed, 0.05)

  _, _, state = update_controller(controller, VM, speed, -0.05)
  assert state.desiredLateralAccel == pytest.approx(-0.05)
