"""Locked-trial checks. Probe results are never eligible for selection."""

from evaluate import here, base, trials, locked, score, measure, seeds, baseline, stock, read, key, parse, events, sc, mt, t, ref, parts, export, csv, np


selected = locked('fine')
search = trials('medium') | trials('fine')
probes = trials('probes')
assert set(selected) <= search
combined = search | probes
print('Search total inc seeds / new runs / additional probes', len(search), len(combined - set(base.grid)), len(probes - search))
# Check rate bounds again on the same clean highway intervals, including the probes.
valid = mt.lookup(sc.clean, t, mt.ts) & (mt.ts >= t[0]) & (mt.ts <= t[-1])
sel = valid[1:] & valid[:-1]
for c in combined:
  q, co = read(c)
  assert q.shape == baseline[0].shape and co.shape == baseline[1].shape
  steps = np.rint(co * 1500)
  up, down = mt.ramp(steps[:-1])
  assert not np.any(((steps[1:] > up) | (steps[1:] < down)) & sel), c
print('Toyota rate bounds checked', len(combined))


# For each chosen point, move just one coordinate ± one final step.
def adjacent(c, d):
  delta = tuple(round(100 * abs(x - y)) for x, y in zip(c, d, strict=True))
  return sum(bool(v) for v in delta) == 1 and all(v == 0 or v == s for v, s in zip(delta, (2, 5, 1, 1), strict=True))


for name, part in parts.items():
  with (here / ('fine-early.csv' if name == 'early' else name + '.csv')).open() as f:
    original = {parse(r['trial']): r for r in csv.DictReader(f)}
  assert set(original) == search | {stock}
  control = measure(part, *baseline)
  rows = {c: score(part, control, c) for c in sorted(probes | set(selected) | set(seeds))}
  for c in rows.keys() & original.keys():
    assert rows[c]['score'] == float(original[c]['score']) and rows[c]['missed'] == original[c]['missed']
  export(here / ('neighbors-' + name + '.csv'), list(rows.values()))
  for _i, c in enumerate(selected):
    near = [rows[d] for d in probes if adjacent(c, d)]
    assert len(near) == 8
    reductions = [100 * (1 - r['score']) for r in near]
    print(
      name,
      key(c),
      'neighbors: min/median/max reductions',
      np.quantile(reductions, [0, 0.5, 1]).round(2),
      'pass original',
      sum(not r['missed'] for r in near),
      'pass both',
      sum(not (r['missed'] or r['extra_missed']) for r in near),
    )
  for c in [*seeds, *selected]:
    print(
      name,
      key(c),
      'mean %',
      round(100 * (1 - rows[c]['score']), 2),
      'miss',
      rows[c]['missed'] or '-',
      'extra',
      rows[c]['extra_missed'] or '-',
      'bias',
      round(rows[c]['bias'], 5),
    )

burst_rows = []
bend_rows = []
window_rows = []
transition_rows = []
clocks = {sc.clock(u): k for k, u in enumerate(t)}
for c in [stock, *seeds, *selected]:
  q, co = read(c)
  y = mt.lookup(co, mt.ts, t)
  trial = key(c)
  if c != stock:
    r = rows[c]
    for n, (k, f) in events.items():
      g = sc.groups[n - 1]
      fit = np.array([[base.amplitude(mt.ts, v, sc.i[j], sc.freq[j]) for v in (baseline[1], co)] for j in g])
      rolling = 100 * (1 - fit[:, 1] / fit[:, 0])
      burst_rows.append(
        {
          'trial': trial,
          'start': sc.clock(t[k]),
          'hz': f,
          'requested': r[f'req{n}'],
          'req_stock': control[f'req{n}'],
          'limited': r[f'out{n}'],
          'limited_stock': control[f'out{n}'],
          'reduction': 100 * (1 - r[f'out{n}'] / control[f'out{n}']),
          'phase_ms': r[f'ms{n}'],
          'rolling': len(g),
          'lower': int(sum(rolling > 0)),
          'worst_pct': min(rolling),
        }
      )
    u = [x for x in burst_rows if x['trial'] == trial]
    print(
      trial,
      'six reductions',
      np.round([x['reduction'] for x in u], 2),
      'later by ms',
      np.round([x['phase_ms'] for x in u], 1),
      'rolling lower/total',
      sum(x['lower'] for x in u),
      sum(x['rolling'] for x in u),
    )
  for w in sorted(base.bend_runs(parts['all']), key=lambda w: w.start):
    bend_rows.append(
      {
        'trial': trial,
        'start': sc.clock(t[w.start]),
        'seconds': (w.stop - w.start) / 20,
        'mph': sc.mph[w].mean(),
        'mean': y[w].mean(),
        'mean_stock': ref[w].mean(),
        'change': (y[w] - ref[w]).mean(),
      }
    )
  for kind, mask, size in [('all', sc.clean, 600), ('nonburst', base.nonburst, 200)]:
    for w in base.windows(mask, size):
      z = mt.spectrum(np.c_[ref[w], y[w]])
      window_rows.append(
        {
          'trial': trial,
          'kind': kind,
          'start': sc.clock(t[w.start]),
          'fast': z['fast'][1],
          'fast_stock': z['fast'][0],
          'slow': z['slow'][1],
          'slow_stock': z['slow'][0],
        }
      )
  # Same four recorded turn-ending landmarks and halfway definition as ../checks.py.
  for stamp, mph, _peak, old_start, old_end, old_half in mt.res:
    k = clocks[stamp]
    v = base.uniform_filter1d(-np.sign(mt.body[k - 1]) * y, 11)[k - 60 : k + 81]
    sec = np.arange(-60, 81) * 0.05
    initial = v[(sec >= -2.5) & (sec <= -1.5)].mean()
    end = v[(sec >= 2.5) & (sec <= 3.5)].mean()
    drops = [sec[a] for a, b in sc.runs(v <= (initial + end) / 2) if b - a >= 6 and -1.5 < sec[a] <= 3.5]
    half = drops[0] if drops and initial - end >= 0.04 else np.nan
    if c == stock:
      assert np.allclose([initial, end, half], [old_start[0], old_end[0], old_half[0]], atol=0.000051, equal_nan=True)
    transition_rows.append({'trial': trial, 'time': stamp, 'mph': mph, 'initial': initial, 'late': end, 'half': half, 'stock_half': old_half[0]})
for name, values in [('bursts', burst_rows), ('bends', bend_rows), ('windows', window_rows), ('transitions', transition_rows)]:
  export(here / (name + '.csv'), values)
