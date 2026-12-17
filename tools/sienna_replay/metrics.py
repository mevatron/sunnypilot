import os
import contextlib
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter1d

here = Path(__file__).resolve().parent / 'work'
with open(os.devnull, 'w') as f, contextlib.redirect_stdout(f):
  import screen as sc
os.chdir(here)
t = sc.t
cs = sc.c0
co = sc.o0
other = os.environ.get('STAGING_CASE', 'on') if __name__ == '__main__' else 'off'
assert other in ('off', 'on', 'v0', 'jerk', 'fork', 'start-factor', 'start-all', 'branch', 'control')
cases = [np.load(n + '.npz') for n in ('off', other)]
qs = [d['out'][:, 0] for d in cases]
ss = [d['co'] for d in cases]
tc = cs[:, 0]
ts = co[:, 0]
assert all(np.isfinite(x).all() for x in qs + ss)
assert np.array_equal(cases[0]['out'][:, 3], cases[1]['out'][:, 3])
assert other in ('v0', 'fork') or np.array_equal(cases[0]['out'][:, 2:5], cases[1]['out'][:, 2:5])


def lookup(x, u, y):
  return x[(np.searchsorted(u, y, 'right') - 1).clip(0)]


def mag(u, x, f):
  return np.linalg.norm(np.linalg.lstsq(np.c_[np.ones(len(u)), u, np.cos(2 * np.pi * f * u), np.sin(2 * np.pi * f * u)], x, rcond=None)[0][2:])


def pairs(z):
  return [round(float(y), 4) for y in z]


def flips(x, dead=0.03):
  y = np.sign(x[np.abs(x) > dead])
  return int(np.count_nonzero(np.diff(y)))


def ramp(last):
  return np.where(last > 0, np.minimum(last + 15, 1500), np.minimum(last + 25, 15)), np.where(
    last > 0, np.maximum(last - 25, -15), np.maximum(last - 15, -1500)
  )


def slew(x, sel):
  y = np.rint(x * 1500)
  a, b = ramp(y[:-1])
  return np.mean(((y[1:] == a) | (y[1:] == b))[sel[1:] & sel[:-1]])


print(f'fixed 3s windows: [stock v1,{other}]; fitted amplitude in normalized torque units. flips only counts traversals across +/-0.03')
for g in sorted(sc.groups, key=lambda g: sc.i[g[0]]):
  j = max(g, key=lambda l: sc.ba[l])
  k = sc.i[j]
  f = sc.freq[j]
  lo = t[k]
  hi = lo + 3e9
  ia = (tc >= lo) & (tc < hi)
  ib = (ts >= lo) & (ts < hi)
  print(
    sc.clock(lo),
    round(f, 2),
    'req',
    pairs([mag((tc[ia] - lo) / 1e9, x[ia], f) for x in qs]),
    'out',
    pairs([mag((ts[ib] - lo) / 1e9, x[ib], f) for x in ss]),
    'sent flips',
    [flips(x[ib]) for x in ss],
    'slew',
    pairs([slew(x, ib) for x in ss]),
    'logged vs replay (max req)',
    np.max(abs(sc.c0[ia, 8] - qs[0][ia])),
  )
print('all eligible', sc.clean.sum() / 20, 'seconds')
mask = sc.clean
grids = [[lookup(x, u, t) for x in z] for z, u in [(qs, tc), (ss, ts)]]
for name, grid, raw, u in zip(['req', 'out'], grids, [qs, ss], [tc, ts], strict=True):
  samp = lookup(mask, t, u) & (u >= t[0]) & (u <= t[-1])
  sel = mask[1:] & mask[:-1]
  print(
    name,
    'torque rms',
    pairs([np.mean(x[samp] ** 2) ** 0.5 for x in raw]),
    'all flips per clean run',
    [sum(flips(x[a:b]) for a, b in sc.runs(samp)) for x in raw],
    '95th abs 100ms change',
    pairs([np.quantile(abs(x[2:] - x[:-2])[sel[1:] & sel[:-1]], 0.95) for x in grid]),
  )
  if name == 'out':
    print('time slew boundary', pairs([slew(x, samp) for x in raw]))
# Identify exits from 4 s smoothed yaw rate times speed, not from either replayed torque.
# Require >=3 s turning, >=4 s clean either side and a nearly straight segment within 4 s.
body = uniform_filter1d(np.nan_to_num(sc.body), 81)
rq = uniform_filter1d(sc.q, 21)
for minmph in [70, 40]:
  clean = sc.fresh & sc.active & ~sc.lane & (sc.s[:, 5] == 0) & (sc.mph >= minmph)
  res = []
  for a, b in sc.runs(clean):
    for sign in [-1, 1]:
      for i, j in sc.runs(sign * body[a:b] >= 0.30):
        i += a
        j += a
        if j - i < 60 or j - a < 80 or b - j < 80 or np.min(abs(body[j : j + 80])) > 0.1 or np.max(sign * rq[i:j]) < 0.3:
          continue
        tslice = slice(j - 60, j + 81)
        phase = np.arange(-60, 81) * 0.05
        yy = [uniform_filter1d(-sign * z, 11)[tslice] for z in grids[1]]
        frac = []
        start = []
        end = []
        for v in yy:
          a0 = np.mean(v[(phase >= -2.5) & (phase <= -1.5)])
          a1 = np.mean(v[(phase >= 2.5) & (phase <= 3.5)])
          start.append(a0)
          end.append(a1)
          isbelow = v <= (a0 + a1) / 2
          cross = [l for l, h in sc.runs(isbelow) if h - l >= 6 and phase[l] > -1.5 and phase[l] <= 3.5]
          frac.append(phase[cross[0]] if cross and a0 - a1 >= 0.04 else np.nan)
        res.append((sc.clock(t[j]), round(sc.mph[j], 1), round(np.max(sign * body[i:j]), 2), pairs(start), pairs(end), pairs(frac)))
  print('curve-exit candidates', minmph, len(res))
  print(*res, sep='\n')
# 30s ordinary clean windows (no overlap) for target-band and slower band tradeoffs
from signals import spectrum

spec = []
for a, b in sc.runs(mask):
  for k in range(a, b - 599, 600):
    spec.append(spectrum(np.column_stack([x[k : k + 600] for x in grids[0] + grids[1]])))
print('30s ordinary windows', len(spec))
if spec:
  for band in ['slow', 'fast']:
    print(band, f'mean spectral RMS, request stock/{other}, limited stock/{other}', pairs(np.mean([d[band] for d in spec], axis=0)))
