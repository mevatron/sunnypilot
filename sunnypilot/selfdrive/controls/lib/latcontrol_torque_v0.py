import math
import numpy as np
from collections import deque

from cereal import log
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.lateral import get_friction
from opendbc.car.toyota.values import CAR as TOYOTA
from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.controls.lib.latcontrol import LatControl
from openpilot.common.pid import PIDController

from openpilot.sunnypilot.selfdrive.controls.lib.latcontrol_torque_ext import LatControlTorqueExt

# At higher speeds (25+mph) we can assume:
# Lateral acceleration achieved by a specific car correlates to
# torque applied to the steering rack. It does not correlate to
# wheel slip, or to speed.

# This controller applies torque to achieve desired lateral
# accelerations. To compensate for the low speed effects the
# proportional gain is increased at low speeds by the PID controller.
# Additionally, there is friction in the steering wheel that needs
# to be overcome to move it at all, this is compensated for too.

KP = 1.0
KI = 0.3
KD = 0.0
INTERP_SPEEDS = [1, 1.5, 2.0, 3.0, 5, 7.5, 10, 15, 30]
KP_INTERP = [250, 120, 65, 30, 11.5, 5.5, 3.5, 2.0, KP]

LP_FILTER_CUTOFF_HZ = 1.2
LAT_ACCEL_REQUEST_BUFFER_SECONDS = 1.0
FRICTION_THRESHOLD = 0.3
VERSION = 0

SIENNA_CURVATURE_DAMPING_START_SPEED = 65 * CV.MPH_TO_MS
SIENNA_CURVATURE_DAMPING_FULL_SPEED = 70 * CV.MPH_TO_MS
SIENNA_CURVATURE_DAMPING_TIME_CONSTANT = 0.5
SIENNA_CURVATURE_DAMPING_MAX_BLEND = 1.0
SIENNA_STRAIGHT_ROAD_FILTER_TIME_CONSTANT = 1.0
SIENNA_STRAIGHT_ROAD_FULL_DAMPING_LAT_ACCEL = 0.1
SIENNA_STRAIGHT_ROAD_NO_DAMPING_LAT_ACCEL = 0.25
SIENNA_RATE_DAMPING_GAIN = 0.1
SIENNA_CURVE_RATE_DAMPING_MAX_BLEND = 0.25
SIENNA_CURVE_RATE_DAMPING_MAX_REQUEST_DELTA = 0.1  # m/s²


class LatControlTorque(LatControl):
  def __init__(self, CP, CP_SP, CI, dt):
    super().__init__(CP, CP_SP, CI, dt)
    self.torque_params = CP.lateralTuning.torque.as_builder()
    self.torque_from_lateral_accel = CI.torque_from_lateral_accel()
    self.lateral_accel_from_torque = CI.lateral_accel_from_torque()
    self.sienna_curvature_damping = CP.carFingerprint == TOYOTA.TOYOTA_SIENNA
    derivative_gain = SIENNA_RATE_DAMPING_GAIN if self.sienna_curvature_damping else KD
    self.pid = PIDController([INTERP_SPEEDS, KP_INTERP], KI, derivative_gain, rate=1/self.dt)
    self.update_limits()
    self.steering_angle_deadzone_deg = self.torque_params.steeringAngleDeadzoneDeg
    self.lat_accel_request_buffer_len = int(LAT_ACCEL_REQUEST_BUFFER_SECONDS / self.dt)
    self.lat_accel_request_buffer = deque([0.] * self.lat_accel_request_buffer_len , maxlen=self.lat_accel_request_buffer_len)
    self.previous_measurement = None
    self.measurement_rate_filter = FirstOrderFilter(0.0, 1 / (2 * np.pi * LP_FILTER_CUTOFF_HZ), self.dt)
    self.desired_curvature_filter = FirstOrderFilter(0.0, SIENNA_CURVATURE_DAMPING_TIME_CONSTANT, self.dt, initialized=False)
    self.slow_desired_lateral_accel_filter = FirstOrderFilter(0.0, SIENNA_STRAIGHT_ROAD_FILTER_TIME_CONSTANT, self.dt, initialized=False)

    self.extension = LatControlTorqueExt(self, CP, CP_SP, CI)

  def update_live_torque_params(self, latAccelFactor, latAccelOffset, friction):
    self.torque_params.latAccelFactor = latAccelFactor
    self.torque_params.latAccelOffset = latAccelOffset
    self.torque_params.friction = friction
    self.update_limits()

  def update_limits(self):
    self.pid.set_limits(self.lateral_accel_from_torque(self.steer_max, self.torque_params),
                        self.lateral_accel_from_torque(-self.steer_max, self.torque_params))

  def update(self, active, CS, VM, params, steer_limited_by_safety, desired_curvature, calibrated_pose, curvature_limited, lat_delay):
    # Override torque params from extension
    if self.extension.update_override_torque_params(self.torque_params):
      self.update_limits()

    pid_log = log.ControlsState.LateralTorqueState.new_message()
    pid_log.version = VERSION
    if not active:
      self.desired_curvature_filter.x = desired_curvature
      self.desired_curvature_filter.initialized = True
      self.slow_desired_lateral_accel_filter.x = desired_curvature * CS.vEgo ** 2
      self.slow_desired_lateral_accel_filter.initialized = True
      self.previous_measurement = None
      self.measurement_rate_filter.x = 0.0
      output_torque = 0.0
      pid_log.active = False
    else:
      filtered_desired_curvature = self.desired_curvature_filter.update(desired_curvature)
      raw_desired_lateral_accel = desired_curvature * CS.vEgo ** 2
      slow_desired_lateral_accel = self.slow_desired_lateral_accel_filter.update(raw_desired_lateral_accel)
      rate_damping_blend = 0.0
      if self.sienna_curvature_damping:
        speed_blend = np.interp(CS.vEgo,
                                [SIENNA_CURVATURE_DAMPING_START_SPEED, SIENNA_CURVATURE_DAMPING_FULL_SPEED],
                                [0.0, SIENNA_CURVATURE_DAMPING_MAX_BLEND])
        straight_road_blend = np.interp(abs(slow_desired_lateral_accel),
                                        [SIENNA_STRAIGHT_ROAD_FULL_DAMPING_LAT_ACCEL, SIENNA_STRAIGHT_ROAD_NO_DAMPING_LAT_ACCEL],
                                        [1.0, 0.0])
        rate_damping_speed_blend = np.interp(CS.vEgo,
                                             [SIENNA_CURVATURE_DAMPING_START_SPEED, SIENNA_CURVATURE_DAMPING_FULL_SPEED],
                                             [0.0, 1.0])
        raw_straight_road_blend = np.interp(abs(raw_desired_lateral_accel),
                                           [SIENNA_STRAIGHT_ROAD_FULL_DAMPING_LAT_ACCEL,
                                            SIENNA_STRAIGHT_ROAD_NO_DAMPING_LAT_ACCEL],
                                           [1.0, 0.0])
        if abs(raw_desired_lateral_accel) + 1e-6 >= SIENNA_STRAIGHT_ROAD_NO_DAMPING_LAT_ACCEL:
          raw_straight_road_blend = 0.0
        # Fade the filter out even if the slow request has not caught up to the curve.
        damping_blend = speed_blend * min(straight_road_blend, raw_straight_road_blend)
        desired_curvature = np.interp(damping_blend, [0.0, 1.0], [desired_curvature, filtered_desired_curvature])

        # Add rate feedback only when the current and slow requests agree on the turn.
        request_delta = abs(raw_desired_lateral_accel - slow_desired_lateral_accel)
        curve_rate_blend = (1.0 - straight_road_blend) * np.interp(request_delta,
                                                                 [0.0, SIENNA_CURVE_RATE_DAMPING_MAX_REQUEST_DELTA],
                                                                 [SIENNA_CURVE_RATE_DAMPING_MAX_BLEND, 0.0])
        rate_damping_blend = rate_damping_speed_blend * max(raw_straight_road_blend, curve_rate_blend)

      measured_curvature = -VM.calc_curvature(math.radians(CS.steeringAngleDeg - params.angleOffsetDeg), CS.vEgo, params.roll)
      roll_compensation = params.roll * ACCELERATION_DUE_TO_GRAVITY
      curvature_deadzone = abs(VM.calc_curvature(math.radians(self.steering_angle_deadzone_deg), CS.vEgo, 0.0))
      lateral_accel_deadzone = curvature_deadzone * CS.vEgo ** 2

      delay_frames = int(np.clip(lat_delay / self.dt, 1, self.lat_accel_request_buffer_len))
      expected_lateral_accel = self.lat_accel_request_buffer[-delay_frames]
      # TODO factor out lateral jerk from error to later replace it with delay independent alternative
      future_desired_lateral_accel = desired_curvature * CS.vEgo ** 2
      self.lat_accel_request_buffer.append(future_desired_lateral_accel)
      gravity_adjusted_future_lateral_accel = future_desired_lateral_accel - roll_compensation
      desired_lateral_jerk = (future_desired_lateral_accel - expected_lateral_accel) / lat_delay

      measurement = measured_curvature * CS.vEgo ** 2
      measurement_rate = 0.0 if self.previous_measurement is None else \
        self.measurement_rate_filter.update((measurement - self.previous_measurement) / self.dt)
      self.previous_measurement = measurement

      setpoint = lat_delay * desired_lateral_jerk + expected_lateral_accel
      error = setpoint - measurement

      # do error correction in lateral acceleration space, convert at end to handle non-linear torque responses correctly
      pid_log.error = float(error)
      ff = gravity_adjusted_future_lateral_accel
      # latAccelOffset corrects roll compensation bias from device roll misalignment relative to car roll
      ff -= self.torque_params.latAccelOffset
      # TODO jerk is weighted by lat_delay for legacy reasons, but should be made independent of it
      ff += get_friction(error, lateral_accel_deadzone, FRICTION_THRESHOLD, self.torque_params)

      freeze_integrator = steer_limited_by_safety or CS.steeringPressed or CS.vEgo < 5
      output_lataccel = self.pid.update(pid_log.error,
                                       -measurement_rate * rate_damping_blend,
                                        feedforward=ff,
                                        speed=CS.vEgo,
                                        freeze_integrator=freeze_integrator)
      output_torque = self.torque_from_lateral_accel(output_lataccel, self.torque_params)

      # Lateral acceleration torque controller extension updates
      # Overrides pid_log.error and output_torque
      pid_log, output_torque = self.extension.update(CS, VM, self.pid, params, ff, pid_log, setpoint, measurement, calibrated_pose, roll_compensation,
                                                     future_desired_lateral_accel, measurement, lateral_accel_deadzone, gravity_adjusted_future_lateral_accel,
                                                     desired_curvature, measured_curvature, steer_limited_by_safety, output_torque)

      pid_log.active = True
      pid_log.p = float(self.pid.p)
      pid_log.i = float(self.pid.i)
      pid_log.d = float(self.pid.d)
      pid_log.f = float(self.pid.f)
      pid_log.output = float(-output_torque) # TODO: log lat accel?
      pid_log.actualLateralAccel = float(measurement)
      pid_log.desiredLateralAccel = float(setpoint)
      pid_log.desiredLateralJerk = float(desired_lateral_jerk)
      pid_log.saturated = bool(self._check_saturation(self.steer_max - abs(output_torque) < 1e-3, CS, steer_limited_by_safety, curvature_limited))

    # TODO left is positive in this convention
    return -output_torque, 0.0, pid_log
