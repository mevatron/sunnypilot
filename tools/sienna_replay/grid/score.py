"""Rank on the early part first; evaluate the locked trial on the later part separately. See ../README.md."""

import contextlib
import csv
import itertools
import os
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import minimum_filter1d, uniform_filter1d

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
here = here.parent / 'work/grid'
with open(os.devnull, 'w') as f, contextlib.redirect_stdout(f):
  import metrics as mt  # same clocks, burst screen, fit, slew, flips and spectra as earlier comparisons
sc = mt.sc
t = sc.t
# Original recording's chronological split: 1012.2 s into the 20 Hz screen.
split = 20244
parts = {'early': t < t[split], 'later': t >= t[split], 'all': np.ones(t.size, bool)}
stock = (0.30, 1.2, 0.19, 0.20)
grid = list(itertools.product((0.1, 0.2, 0.3), (0.6, 0.9, 1.2), (0.12, 0.19, 0.26), (0.20, 0.25, 0.30)))
grid += [(0.0, 1.2, 0.19, r) for r in (0.2, 0.25, 0.30)]
assert len(set(grid)) == 84


def key(case):
  return '{:.2f}_{:.1f}_{:.2f}_{:.2f}'.format(*case)


def read(case):
  with np.load(here / (key(case) + '.npz')) as a:
    assert np.array_equal(a['trial'], case)
    return a['request'], a['co']


if __name__ == '__main__' and sys.argv[1:] == ['jobs']:
  for case in grid:
    if (here / (key(case) + '.npz')).exists():
      read(case)
    else:
      print(key(case).replace('_', ' '))
  sys.exit(0)

baseline = read(stock)
assert np.array_equal(baseline[0], mt.qs[0]) and np.array_equal(baseline[1], mt.ss[0])
ref = mt.lookup(baseline[1], mt.ts, t)
nonburst = sc.clean.copy()
events = {}
for n, group in enumerate(sc.groups, 1):
  j = max(group, key=lambda ix: sc.ba[ix])
  events[n] = (sc.i[j], sc.freq[j])
  nonburst[sc.i[group[0]] : sc.i[group[-1]] + 60] = False
assert len(events) == 6
usual = sc.fresh & sc.active & ~sc.lane & (sc.s[:, 5] == 0) & (sc.mph >= 5) & (sc.mph < 70)
valid = usual | sc.clean


def windows(mask, size):
  return [slice(i, i + size) for a, b in sc.runs(mask) for i in range(a, b - size + 1, size)]


def amplitude(u, x, k, freq):
  lo = t[k]
  idx = slice(*np.searchsorted(u, [lo, lo + 3e9]))
  return mt.mag((u[idx] - lo) * 1e-9, x[idx], freq)


def bend_runs(part):
  for sign in (-1, 1):
    for a, b in sc.runs(valid & part & (sign * mt.body >= 0.30)):
      if b - a >= 60:
        yield slice(a, b)


def measure(part, q, co):
  mask = sc.clean & part
  clean100 = mt.lookup(mask, t, mt.ts) & (mt.ts >= t[0]) & (mt.ts <= t[-1])
  y = mt.lookup(co, mt.ts, t)
  d = {}
  for n, (k, freq) in events.items():
    if part[k]:
      assert mask[k : k + 60].all()
      d[f'out{n}'] = amplitude(mt.ts, co, k, freq)
      d[f'req{n}'] = amplitude(mt.tc, q, k, freq)
  for threshold in (3, 5, 8):
    d[f'flips{threshold}'] = sum(mt.flips(co[a:b], threshold / 100) for a, b in sc.runs(clean100))
  d['slew'] = mt.slew(co, clean100)
  pair = mask[2:] & mask[1:-1] & mask[:-2]
  d['step95'] = np.quantile(abs(y[2:] - y[:-2])[pair], 0.95)
  w30 = [mt.spectrum(y[s, None]) for s in windows(mask, 600)]
  for band in ('fast', 'slow'):
    d[band] = np.mean([w[band][0] for w in w30])
  d['nonburst'] = np.mean([mt.spectrum(y[s, None])['fast'][0] for s in windows(part & nonburst, 200)])
  delta = y - ref
  smooth = uniform_filter1d(delta, 21)
  for lo, hi in ((5, 40), (40, 70), (70, np.inf)):
    eligible = part & valid & (sc.mph >= lo) & (sc.mph < hi)
    inside = minimum_filter1d(eligible.astype('i1'), 21, mode='constant').astype(bool)
    d[f'diff{lo}'] = np.mean(smooth[inside] ** 2) ** 0.5
  d['bend'] = max(abs(delta[s].mean()) for s in bend_runs(part))
  assert np.all(np.isfinite(list(d.values())))
  return d


def evaluate(case, values, control):
  ratios = [values[k] / control[k] for k in values if k.startswith('out')]
  checks = {
    'limited': max(ratios) <= 1,
    'request': all(values[k] <= control[k] for k in values if k.startswith('req')),
    'slew': values['slew'] <= control['slew'],
    'nonburst': values['nonburst'] <= control['nonburst'],
    'slow': values['slow'] <= 1.05 * control['slow'],
    'bend': values['bend'] <= 0.030,
  }
  for speed in (5, 40, 70):
    checks[f'diff{speed}'] = values[f'diff{speed}'] <= 0.020
  return dict(
    trial=key(case), diagnostic=int(case[0] == 0), score=np.mean(ratios), worst=max(ratios), missed=' '.join(k for k, v in checks.items() if not v), **values
  )


def export(name, rows):
  with (here / name).open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


def run(part_name, cases):
  part = parts[part_name]
  print(
    part_name,
    'clean s',
    sum(sc.clean & part) / 20,
    '30s windows',
    len(windows(sc.clean & part, 600)),
    'nonburst 10s windows',
    len(windows(nonburst & part, 200)),
    'bends',
    len(list(bend_runs(part))),
  )
  control = measure(part, *baseline)
  rows = [evaluate(case, measure(part, *read(case)), control) for case in cases]
  assert sum(r['trial'] == key(stock) and r['score'] == 1 and not r['missed'] for r in rows) == 1
  if part_name == 'early':
    rows.sort(key=lambda r: r['score'])
  export(part_name + '.csv', rows)
  return rows


if __name__ == '__main__':
  (mode,) = sys.argv[1:]
  lock = here / 'selection.txt'
  if mode == 'select':
    rows = run('early', grid)
    eligible = [r for r in rows if not r['diagnostic'] and not r['missed']]
    picked = eligible[0]['trial']
    if lock.exists():
      assert lock.read_text().strip() == picked
    else:
      lock.write_text(picked + '\n')
    print('eligible incl stock', len(eligible), 'locked', picked)
    for r in [next(r for r in rows if not r['diagnostic']), *eligible[:4], next(r for r in rows if r['diagnostic'])]:
      print(r['trial'], round(r['score'], 4), round(r['worst'], 4), r['missed'])
  elif mode == 'check':
    picked = lock.read_text().strip()
    with (here / 'early.csv').open() as f:
      ranking = list(csv.DictReader(f))
    assert picked == next(r['trial'] for r in ranking if r['diagnostic'] == '0' and not r['missed'])
    cases = [tuple(map(float, r['trial'].split('_'))) for r in ranking]
    assert set(cases) == set(grid)
    for name in ('later', 'all'):
      rows = run(name, cases)
      for r in rows:
        if r['trial'] in (key(stock), picked):
          print({k: round(float(v), 5) if k not in ('trial', 'missed') else v for k, v in r.items()})
  else:
    raise ValueError(mode)
