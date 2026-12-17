"""Host adapters for message construction, read-only parameters and Toyota scalar conversion.
The controller, learned weights, vehicle model, limiter, PID and filters run from pinned sources.
"""

import sys
import pathlib
from types import SimpleNamespace as N, ModuleType

here = pathlib.Path(__file__).resolve().parent / 'work'
src = here / 'src'
dbc = src / 'opendbc_repo'
sys.path[:0] = [str(src), str(dbc)]


def stub(name, **kw):
  m = ModuleType(name)
  vars(m).update(kw)
  sys.modules[name] = m
  return m


# Use the pinned sources even when the checkout is on PYTHONPATH.
stub('openpilot', __path__=[str(src / 'openpilot')])
stub('opendbc', __path__=[str(dbc / 'opendbc')])


class Pars:
  nn = False
  jerk = False

  def get_bool(self, n):
    assert n in ('NeuralNetworkLateralControl', 'EnforceTorqueControl', 'TorqueParamsOverrideEnabled', 'LateralJerkTorqueController')
    return (n == 'NeuralNetworkLateralControl' and self.nn) or (n == 'LateralJerkTorqueController' and self.jerk)


class Torq(N):
  def as_builder(self):
    return Torq(**vars(self))


class CPType:
  LateralTorqueTuning = Torq


st = stub('opendbc.car.structs', CarParams=CPType)
stub(
  'opendbc.car',
  __path__=[str(dbc / 'opendbc/car')],
  structs=st,
  DT_CTRL=0.01,
  ACCELERATION_DUE_TO_GRAVITY=9.81,
  rate_limit=lambda x, y, d, u: min(max(x, y + d), y + u),
)
stub('openpilot.cereal', log=N(ControlsState=N(LateralTorqueState=N(new_message=N))))
stub('openpilot.common.params', Params=Pars)
stub('openpilot.common.realtime', DT_CTRL=0.01, DT_MDL=0.05)
stub('openpilot.selfdrive.locationd.helpers', Pose=N)
stub('openpilot.sunnypilot.selfdrive.controls.lib.nnlc.helpers', MOCK_MODEL_PATH='MOCK.json')
from collections import namedtuple

stub('opendbc.sunnypilot.car.interfaces', LatControlInputs=namedtuple('LatControlInputs', 'lateral_acceleration roll_compensation vego aego'))


class CI:
  def torque_from_lateral_accel(self):
    return lambda a, p: a / float(p.latAccelFactor)

  def lateral_accel_from_torque(self):
    return lambda q, p: q * float(p.latAccelFactor)

  def torque_from_lateral_accel_in_torque_space(self):
    return lambda i, p, gravity_adjusted: i.lateral_acceleration / float(p.latAccelFactor)


limits = N(STEER_MAX=1500, STEER_DELTA_UP=15, STEER_DELTA_DOWN=25, STEER_ERROR_MAX=350)
model_path = str(src / 'openpilot/sunnypilot/neural_network_data/neural_network_lateral_control/TOYOTA_SIENNA.json')
