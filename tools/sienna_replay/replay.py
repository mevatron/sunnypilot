"""Replay a single controller on recorded inputs, never issuing vehicle commands."""

import argparse
import os
import sys
from pathlib import Path
import numpy as np

# Install the host adapters before importing the pinned controllers.
from runtime import here, Pars, N, Torq, stub, CI, model_path, limits

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('mode', choices=('off', 'on', 'v0', 'jerk', 'fork', 'start-factor', 'start-all', 'grid', 'branch', 'control'))
ap.add_argument('--trial', type=float, nargs=4, metavar=('GAIN', 'HZ', 'PREVIEW', 'RAMP'))
ap.add_argument('--refine', action='store_true', help='write separately with two decimal places on all four axes')
args = ap.parse_args()
mode = args.mode
if not __debug__:
  ap.error('replay validation requires Python assertions')
if not (here / 'cp.bin').is_file():
  ap.error('run bash prepare first')
os.chdir(here)
from opendbc.car.vehicle_model import VehicleModel
from opendbc.car.lateral import apply_meas_steer_torque_limits
from openpilot.selfdrive.controls.lib.latcontrol_torque import LatControlTorque

if args.refine and mode != 'grid':
  ap.error('--refine requires grid')
if (mode == 'grid') != (args.trial is not None):
  ap.error('grid requires --trial and no other mode accepts it')
if mode == 'grid':
  if not all(np.isfinite(args.trial)) or args.trial[1] <= 0 or args.trial[3] <= 0:
    ap.error('Expected finite inputs, positive cutoff and ramp')
  # Process-local overrides for offline v1 replay only. No changes to pinned source, learned friction or torque caps.
  from openpilot.selfdrive.controls.lib import latcontrol_torque as v1

  assert (v1.JERK_GAIN, v1.LP_FILTER_CUTOFF_HZ, v1.JERK_LOOKAHEAD_SECONDS, v1.FRICTION_THRESHOLD) == (0.3, 1.2, 0.19, 0.2)
  assert v1.LatControlTorque is LatControlTorque
  v1.JERK_GAIN, v1.LP_FILTER_CUTOFF_HZ, v1.JERK_LOOKAHEAD_SECONDS, v1.FRICTION_THRESHOLD = args.trial
Pars.nn = mode == 'on'
Pars.jerk = mode == 'jerk'
if mode == 'v0':
  from openpilot.sunnypilot.selfdrive.controls.lib.latcontrol_torque_v0 import LatControlTorque
if mode in ('branch', 'control'):
  stub('opendbc.car.toyota.values', CAR=N(TOYOTA_SIENNA='TOYOTA_SIENNA'))
  # Import the actual checkout separately from the stock module used for the grid.
  sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'openpilot/selfdrive/controls/lib'))
  from latcontrol_torque import LatControlTorque
if mode == 'fork':
  sys.path.insert(0, str(here))
  from openpilot.common.constants import CV

  stub('cereal', log=sys.modules['openpilot.cereal'].log)
  stub('opendbc.car.common.conversions', Conversions=CV)
  stub('opendbc.car.toyota.values', CAR=N(TOYOTA_SIENNA='TOYOTA_SIENNA'))
  from fork_v0 import LatControlTorque


def read(n, w):
  a = np.fromfile(n + '.bin').reshape(-1, w)
  return a if (np.diff(a[:, 0]) >= 0).all() else a[np.argsort(a[:, 0], kind='stable')]


def ix(a, t):
  return np.searchsorted(a[:, 0], t, side='right') - 1


c = read('cl', 13)
car = read('car', 9)
o = read('co', 3)
a = read('act', 5)
v = read('vp', 5)
tp = read('tp', 6)
p = read('pred', 101)
delay = read('delay', 4)
poll = read('poll', 1)
cp = read('cp', 13)[0, 1:]
assert np.array_equal(c[:, 9], a[:, 3])
assert len(o) == len(car) and np.max(abs(o[:, 0] - car[:, 0])) < 1e7
CP = N(
  **dict(
    zip(
      (
        'wheelbase centerToFront rotationalInertiaPerMass tireStiffnessFrontPerMass tireStiffnessRearPerMass steerRatio steerLimitTimer steerActuatorDelay'
      ).split(),
      cp[:8],
      strict=True,
    )
  ),
  lateralTuning=N(torque=Torq(**dict(zip('latAccelFactor latAccelOffset friction steeringAngleDeadzoneDeg'.split(), cp[8:], strict=True)))),
)
# Negative control changes only the fingerprint, not the recorded vehicle dynamics.
CP.carFingerprint = 'TOYOTA_SIENNA_4TH_GEN' if mode == 'control' else 'TOYOTA_SIENNA'
# Offline sensitivity only. Leave this recording and its estimator status flags intact.
if mode.startswith('start-'):
  assert np.array_equal(tp[0, 3:], cp[8:11])
  if mode == 'start-factor':
    tp[:, 3] = tp[0, 3]
  else:
    tp[:, 3:] = tp[0, 3:].copy()
SP = N(neuralNetworkLateralControl=N(model=N(path=model_path)))
la = LatControlTorque(CP, SP, CI(), 0.01)
vm = VehicleModel(CP)
update_params = la.update_live_torque_params if mode == 'fork' else la.update_torque_parameters
# controlsd polls selfdriveState; actual model frame and pitch are independently recorded for each controller tick.
t = c[:, 0]
poll_ix = ix(poll, t)
sample = np.where(poll_ix >= 0, poll[poll_ix, 0], t)
sample = np.where(t - sample < 8e6, sample, t - 1e6)
si = ix(car, sample).clip(0)
vi = ix(v, sample).clip(0)
ti = ix(tp, sample)
pi = ix(p, c[:, 3])
di = ix(delay, sample)
oi = ix(o, sample)
ai = ix(a, o[:, 0])
out = np.zeros((len(c), 6))
co = np.zeros(len(o))
next_card = 0
last = 0
limited = False
mi = -2
pt = -1
last_delay = None
CS = N()
lp = N()
pose = N(orientation=N())
ml = None
for k, row in enumerate(c):
  # card publishes its *previous* output, then applies newest completed carControl with this cycle's EPS observation.
  while next_card < len(o) and o[next_card, 0] < row[0]:
    j = next_card
    co[j] = last / 1500
    h = ai[j]
    cs = car[j]
    last = apply_meas_steer_torque_limits(round(out[h, 0] * 1500), last, cs[6], limits) if 0 <= h < k and c[h, 2] and abs(cs[7]) < 500 else 0
    next_card += 1
  sc = car[si[k]]
  CS.vEgo, CS.aEgo, CS.steeringAngleDeg, CS.steeringRateDeg = sc[2:6]
  CS.steeringPressed = bool(sc[8])
  lp.angleOffsetDeg, lp.roll, x, sr = v[vi[k], 1:]
  vm.update_params(max(0.1, x), max(0.1, sr))
  h = ti[k]
  if h >= 0 and h != pt and tp[h, 1] and tp[h, 2]:
    update_params(*tp[h, 3:])
    la.extension.update_limits()
    pt = h
  h = pi[k]
  assert h < 0 or p[h, 0] == row[3] or not row[2]
  if h != mi:
    ml = N(orientation=N(x=p[h, 2:35], y=p[h, 35:68]), acceleration=N(y=p[h, 68:101])) if h >= 0 else None
    la.extension.update_model_v2(ml)
    mi = h
  lag = delay[di[k], 2] if di[k] >= 0 else 0.0
  if lag != last_delay:
    la.extension.update_lateral_lag(lag)
    last_delay = lag
  pose.orientation.pitch = a[k, 2]
  active = bool(row[2])
  if not active:
    la.reset()
  q, _, l = la.update(active, CS, vm, lp, limited, row[5], pose if np.isfinite(a[k, 2]) else None, False, lag)
  if active:
    limited = abs(q - (co[oi[k]] if oi[k] >= 0 else 0.0)) > 0.01
  out[k] = [
    q,
    getattr(l, 'i', 0),
    getattr(l, 'desiredLateralAccel', 0),
    getattr(l, 'actualLateralAccel', 0),
    getattr(l, 'desiredLateralJerk', 0),
    la.extension._pid.i,
  ]
assert la.extension.enabled == Pars.nn and la.extension.has_nn_model and la.extension._jerk_aware_enabled == Pars.jerk
assert l.version == (0 if mode in ('v0', 'fork') else 1)
if mode == 'fork':
  assert la.sienna_curvature_damping
if mode == 'grid':
  ref = np.load('off.npz')
  assert la.lookahead_frames == round(args.trial[2] * 100)
  assert np.array_equal(out[:, 2:4], ref['out'][:, 2:4]) and np.isfinite(out).all() and np.isfinite(co).all()
  assert np.max(abs(out[:, 0])) <= 1.0 and np.max(abs(co)) <= 1.0
  if args.trial == [0.3, 1.2, 0.19, 0.2]:
    assert np.array_equal(out, ref['out']) and np.array_equal(co, ref['co'])
  name = ('grid/refine/%.2f_%.2f_%.2f_%.2f' if args.refine else 'grid/%.2f_%.1f_%.2f_%.2f') % tuple(args.trial)
  assert list(map(float, name.rsplit('/', maxsplit=1)[-1].split('_'))) == args.trial
  np.savez(name + '.npz', trial=args.trial, request=out[:, 0], co=co)
  print(name, len(t), 'OK', flush=True)
  sys.exit(0)
np.savez(mode + '.npz', out=out, co=co)
good = (car[si, 2] >= 70 * 0.44704) & (c[:, 2] > 0)
oca = car[:, 2] >= 70 * 0.44704
if mode == 'off':
  for name, err in [
    ('request', out[good, 0] - c[good, 9]),
    ('Toyota output', co[oca] - o[oca, 2]),
    ('setpoint', out[good, 2] - c[good, 6]),
    ('measurement', out[good, 3] - c[good, 7]),
    ('integrator', out[good, 1] - c[good, 11]),
  ]:
    print(name, 'abs errors median p95 p99 max', np.quantile(abs(err), [0.5, 0.95, 0.99, 1]), 'rms', np.mean(err**2) ** 0.5, flush=True)
print(mode, len(t), good.sum(), 'ticks at >=70; NNLC extension I range', np.ptp(out[:, 5]))
