"""Score refinements with the original replay metrics. Do not use later results for selection."""

import csv
import sys
import numpy as np
from search import here, base, key, parse, read, trials, seeds
from score import baseline, ref, parts, mt, sc, t, events, stock, measure, evaluate, export


def relative_ms(cmd, k, f):
  # Phase of two simulated post-limiter commands, not physical delay. Same fit as ../checks.py.
  sl = slice(*np.searchsorted(mt.ts, [t[k], t[k] + 3e9]))
  x = (mt.ts[sl] - t[k]) * 1e-9
  theta = 2 * np.pi * f * x
  X = np.c_[np.ones_like(x), x, np.cos(theta), np.sin(theta)]
  p, r = np.linalg.lstsq(X, np.c_[baseline[1][sl], cmd[sl]], rcond=None)[0][-2:]
  z = p - 1j * r
  return np.angle(z[0] / z[1]) * 1000 / (2 * np.pi * f)


def score(part, control, case):
  q, co = read(case)
  v = measure(part, q, co)
  row = evaluate(case, v, control)
  row['trial'] = key(case)  # coarse format has only one decimal for Hz
  mask = part & sc.clean
  row['bias'] = np.mean((mt.lookup(co, mt.ts, t) - ref)[mask])
  phase = {f'ms{n}': relative_ms(co, k, f) for n, (k, f) in events.items() if part[k]}
  row.update(phase)
  row['phase_max'] = max(map(abs, phase.values()))
  row['rms_max'] = max(row[k] for k in ('diff5', 'diff40', 'diff70'))
  extra = {'phase': row['phase_max'] <= 32, 'bias': abs(row['bias']) <= 0.007, 'rms': row['rms_max'] <= 0.010, 'bend': v['bend'] <= 0.015}
  row['extra_missed'] = ' '.join(k for k, ok in extra.items() if not ok)
  assert np.isfinite([*phase.values(), row['bias']]).all()
  return row


def table(name, cases):
  part = parts[name]
  control = measure(part, *baseline)
  rows = {c: score(part, control, c) for c in [stock, *sorted(cases)]}
  assert rows[stock]['score'] == 1 and not rows[stock]['missed'] and not rows[stock]['extra_missed']
  with (here.parent / (name + '.csv')).open() as f:
    old = {r['trial']: r for r in csv.DictReader(f)}
  for c in [stock, *seeds]:
    saved = old[base.key(c)]
    assert rows[c]['missed'] == saved['missed'] and rows[c]['score'] == float(saved['score'])
  return rows


def choose(rows):
  ranked = sorted((c for c in rows if c != stock and not rows[c]['missed']), key=lambda c: (rows[c]['score'], c))
  secondary = [c for c in ranked if not rows[c]['extra_missed']]
  first = ranked[0]
  second = next((c for c in secondary if c != first), seeds[1])
  assert first != second and second in secondary
  print('original screens / tighter (ex stock)', len(ranked), len(secondary))
  return [first, second]


def display(cases, rows):
  for c in cases:
    r = rows[c]
    print(
      key(c),
      'reduction/worst %',
      round(100 * (1 - r['score']), 2),
      round(100 * (1 - r['worst']), 2),
      'phase ms, bias, rms, bend',
      round(r['phase_max'], 1),
      *[round(r[k], 5) for k in ('bias', 'rms_max', 'bend')],
      'original fails:',
      r['missed'] or '-',
      'extra fails:',
      r['extra_missed'] or '-',
    )


def locked(stage):
  return [parse(line) for line in (here / (stage + '.lock')).read_text().split()]


def select(stage):

  new = trials(stage)
  cases = trials('medium') | new
  print(stage, 'neighborhood', len(new), 'total unique incl seeds', len(cases))
  rows = table('early', cases)
  selected = choose(rows)
  order = sorted(rows, key=lambda c: (rows[c]['score'], c))
  export(here / (stage + '-early.csv'), [rows[c] for c in order])
  lock = here / (stage + '.lock')
  if lock.exists():
    assert locked(stage) == selected
  else:
    lock.write_text(''.join(key(c) + '\n' for c in selected))
  print('Locked (primary / lower change):')
  display(selected, rows)
  print('Original seeds / unconstrained minimum:')
  display([*seeds, order[0]], rows)


def check():
  cases = trials('medium') | trials('fine')
  selected = locked('fine')
  early = table('early', cases)
  assert selected == choose(early)
  order = sorted(early, key=lambda c: (early[c]['score'], c))
  for name in ('later', 'all'):
    rows = table(name, cases)
    export(here / (name + '.csv'), [rows[c] for c in order])
    print(name, 'primary / lower change / coarse seeds / medium locks')
    display([*selected, *seeds, *locked('medium')], rows)


if __name__ == '__main__':
  (stage,) = sys.argv[1:]
  if stage == 'check':
    check()
  else:
    select(stage)
