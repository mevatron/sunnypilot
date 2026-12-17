"""Post-selection diagnostics, never used to rank the trials."""

from score import (
  here,
  read,
  key,
  grid,
  np,
  mt,
  sc,
  t,
  parts,
  events,
  baseline,
  ref,
  valid,
  nonburst,
  uniform_filter1d,
  minimum_filter1d,
  measure,
  export,
  amplitude,
  bend_runs,
  windows,
)

locked = (here / 'selection.txt').read_text().strip()
(trial,) = [case for case in grid if key(case) == locked]
q, co = read(trial)
y = mt.lookup(co, mt.ts, t)
actual = measure(parts['all'], sc.c0[:, 8], sc.o0[:, 2])
a = measure(parts['all'], *baseline)
b = measure(parts['all'], q, co)
assert (a['flips3'], a['flips5'], a['flips8']) == (275, 256, 211)
assert round(a['fast'], 4) == 0.0421 and round(a['slow'], 4) == 0.0556 and round(a['slew'], 4) == 0.4296
assert len(events) == 6 and len(windows(sc.clean, 600)) == 7
print('stock vs actual max limited fit error', max(abs(a[f'out{n}'] - actual[f'out{n}']) for n in events))


def relative_ms(u, old, new, k, f):
  # Phase difference of two commands on identical inputs; not the vehicle's response delay.
  idx = (u >= t[k]) & (u < t[k] + 3e9)
  dt = (u[idx] - t[k]) * 1e-9
  theta = 2 * np.pi * f * dt
  design = np.c_[np.ones_like(dt), dt, np.cos(theta), np.sin(theta)]
  p, r = np.linalg.lstsq(design, np.c_[old[idx], new[idx]], rcond=None)[0][-2:]
  z = p - 1j * r
  return np.angle(z[0] / z[1]) * 1000 / (2 * np.pi * f)


rows = []
for n, (k, f) in events.items():
  # All qualifying rolling 3s fits, without treating them as independent evidence.
  fits = np.array([[amplitude(mt.ts, z, sc.i[j], sc.freq[j]) for z in (baseline[1], co)] for j in sc.groups[n - 1]])
  change = 100 * (fits[:, 1] / fits[:, 0] - 1)
  v = f'out{n}'
  r = f'req{n}'
  rows.append(
    {
      'time': sc.clock(t[k]),
      'hz': f,
      'req_stock': a[r],
      'req_selected': b[r],
      'actual': actual[v],
      'stock': a[v],
      'selected': b[v],
      'pct': 100 * (b[v] / a[v] - 1),
      'req_later_ms': relative_ms(mt.tc, baseline[0], q, k, f),
      'out_later_ms': relative_ms(mt.ts, baseline[1], co, k, f),
      'rolling': len(change),
      'lower': int(sum(change < 0)),
      'median_pct': np.median(change),
      'worst_pct': max(change),
      'max_baseline': max(fits[:, 0]),
      'max_selected': max(fits[:, 1]),
    }
  )
  print(
    'burst',
    n,
    sc.clock(t[k]),
    'pct',
    round(rows[-1]['pct'], 2),
    'all rolling lower',
    sum(change < 0),
    '/',
    len(change),
    'pct p05,50,95,max',
    np.quantile(change, [0.05, 0.5, 0.95, 1]).round(2),
  )
export('bursts.csv', rows)
print('rolling lower/total', sum(r['lower'] for r in rows), sum(r['rolling'] for r in rows))
for signal in ('out', 'req'):
  for ids in (range(1, 3), range(3, 7), range(1, 7)):
    cols = [f'{signal}{i}' for i in ids]
    print(
      signal,
      ids,
      'stock vs trial mean',
      np.round([np.mean([x[c] for c in cols]) for x in (a, b)], 5),
      'mean pct',
      round(100 * np.mean([b[c] / a[c] - 1 for c in cols]), 2),
    )
# Reject any rate-bound violation during the continuous eligible highway portions.
clean100 = mt.lookup(sc.clean, t, mt.ts) & (mt.ts >= t[0]) & (mt.ts <= t[-1])
sel = clean100[1:] & clean100[:-1]
for case in grid:
  _, cmd = read(case)
  steps = np.rint(cmd * 1500)
  upper, lower = mt.ramp(steps[:-1])
  assert not (((steps[1:] > upper) | (steps[1:] < lower)) & sel).any(), case
print('Toyota step bounds OK for', len(grid), 'trials')
rows = []
for kind, mask, size in [('all', sc.clean, 600), ('nonburst', nonburst, 200)]:
  for w in windows(mask, size):
    s = mt.spectrum(np.c_[ref[w], y[w]])
    rows.append(
      {
        'kind': kind,
        'time': sc.clock(t[w.start]),
        'seconds': size / 20,
        'fast_stock': s['fast'][0],
        'fast_trial': s['fast'][1],
        'slow_stock': s['slow'][0],
        'slow_trial': s['slow'][1],
      }
    )
  g = [r for r in rows if r['kind'] == kind]
  print(kind, 'fast lower', sum(r['fast_trial'] < r['fast_stock'] for r in g), '/', len(g))
export('windows.csv', rows)
rows = []
for w in sorted(bend_runs(parts['all']), key=lambda s: s.start):
  rows.append(
    {
      'time': sc.clock(t[w.start]),
      'seconds': (w.stop - w.start) / 20,
      'mph': sc.mph[w].mean(),
      'body': mt.body[w].mean(),
      'mean_stock': ref[w].mean(),
      'mean_trial': y[w].mean(),
      'difference': (y[w] - ref[w]).mean(),
    }
  )
export('bends.csv', rows)
print('largest signed bend mean shift', max(rows, key=lambda r: abs(r['difference'])))
print('largest on highway', max([r for r in rows if r['mph'] >= 70], key=lambda r: abs(r['difference'])))
# Same turn-ending landmarks as in metrics.py. Signed torque in original turn direction, 0.55 s smoothed.
rows = []
clock = {sc.clock(u): k for k, u in enumerate(t)}
for stamp, mph, peak, old_start, old_end, old_frac in mt.res:
  k = clock[stamp]
  sign = np.sign(mt.body[k - 1])
  phase = np.arange(-60, 81) * 0.05
  d = {'time': stamp, 'mph': mph, 'peak': peak}
  for label, signal in [('stock', ref), ('trial', y)]:
    seg = uniform_filter1d(-sign * signal, 11)[k - 60 : k + 81]
    initial = np.mean(seg[(phase >= -2.5) & (phase <= -1.5)])
    end = np.mean(seg[(phase >= 2.5) & (phase <= 3.5)])
    below = [phase[l] for l, h in sc.runs(seg <= (initial + end) / 2) if h - l >= 6 and -1.5 < phase[l] <= 3.5]
    d[label + '_early'] = initial
    d[label + '_late'] = end
    d[label + '_half'] = below[0] if below and initial - end >= 0.04 else np.nan
  assert np.allclose([d['stock_early'], d['stock_late'], d['stock_half']], [old_start[0], old_end[0], old_frac[0]], atol=0.000051, equal_nan=True)
  rows.append(d)
  print('transition', stamp, mph, 'initial/final/half', np.round(list(d.values())[3:], 4))
export('transitions.csv', rows)
# Check effects during faster maneuvers rather than only average bend effort.
change = uniform_filter1d(y - ref, 11)
trend = uniform_filter1d(sc.q, 21)
ramp = abs(np.roll(trend, -10) - np.roll(trend, 10)) >= 0.25
for lo, hi in [(5, 40), (40, 70), (70, np.inf)]:
  who = valid & (sc.mph >= lo) & (sc.mph < hi)
  inside = minimum_filter1d(who.astype('i1'), 41, mode='constant').astype(bool)
  cut = inside & ramp
  print(
    'mph',
    lo,
    '0.55s mean abs diff p95 peak',
    np.quantile(abs(change[inside]), [0.95, 1]).round(4),
    'rapid-turn demand s',
    cut.sum() / 20,
    'diff p95 peak',
    np.quantile(abs(change[cut]), [0.95, 1]).round(4) if cut.any() else '-',
  )
