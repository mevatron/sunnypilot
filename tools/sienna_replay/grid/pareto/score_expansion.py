"""Independent, absolute objective pairs on the same pinned controller runs."""

import csv
import json
import numpy as np
from expand import here, cases, previous, read, parse
from evaluate import score, stock
from score import parts, baseline, measure, t, mt, sc, events, export


def fits(x, clock, k, f):
  sl = slice(*np.searchsorted(clock, [t[k], t[k] + 3e9]))
  u = (clock[sl] - t[k]) * 1e-9
  phi = u * 2 * np.pi * f
  p, r = np.linalg.lstsq(np.c_[np.ones_like(u), u, np.cos(phi), np.sin(phi)], x[sl], rcond=None)[0][-2:]
  return p - 1j * r


def ms(x, y, f):
  return np.angle(x / y) * 1000 / (2 * np.pi * f)


def frontier(pairs):
  # Both lower is better. Tied points share membership; do not collapse equal x incorrectly.
  ordered = sorted(range(len(pairs)), key=lambda i: pairs[i])
  best = float('inf')
  result = []
  for i in ordered:
    y = pairs[i][1]
    if y < best or (result and pairs[result[-1]] == pairs[i]):
      result.append(i)
      best = y
  return result


def verify(pairs, idx):
  # Independent pairwise definition using the complete set, not just the sorted envelope.
  p = np.array(pairs)
  assert np.isfinite(p).all()
  dom = np.all(p[:, None] <= p[None, :], axis=2) & np.any(p[:, None] < p[None, :], axis=2)
  assert set(idx) == set(np.flatnonzero(~dom.any(0)))
  assert not dom[:, idx].any()


assert frontier([(1, 4), (1, 3), (1, 3), (3, 3), (2, 2), (4, 1)]) == [1, 2, 4, 5]
measures = ('slow', 'slew', 'gap')


def main():
  # Loading every case below checks completeness even on a resumed search.
  valid = mt.lookup(sc.clean, t, mt.ts) & (mt.ts >= t[0]) & (mt.ts <= t[-1])
  sel = valid[1:] & valid[:-1]
  controls = {label: measure(part, *baseline) for label, part in parts.items()}
  scores = {label: [] for label in parts}
  ref = [(fits(baseline[0], mt.tc, k, f), fits(baseline[1], mt.ts, k, f)) for k, f in events.values()]
  for i, case in enumerate(cases):
    q, co = read(case)
    assert all(a.shape == b.shape and np.isfinite(a).all() and np.max(abs(a)) <= 1 for a, b in zip((q, co), baseline, strict=True))
    steps = np.rint(co * 1500)
    up, down = mt.ramp(steps[:-1])
    assert not np.any(((steps[1:] > up) | (steps[1:] < down)) & sel)
    if case == stock:
      assert all(np.array_equal(a, b) for a, b in zip((q, co), baseline, strict=True))
    data = {}
    for n, (k, f) in events.items():
      req = fits(q, mt.tc, k, f)
      out = fits(co, mt.ts, k, f)
      assert abs(req) > 0.001 and abs(out) > 0.001
      data[n] = (abs(req), abs(out), ms(ref[n - 1][0], req, f), ms(req, out, f))
    for label, part in parts.items():
      r = score(part, controls[label], case)
      ids = [n for n, (k, f) in events.items() if part[k]]
      assert len(ids) == {'early': 2, 'later': 4, 'all': 6}[label]
      for n in ids:
        rq, ot, dr, gap = data[n]
        assert abs(rq - r[f'req{n}']) < 1e-9 and abs(ot - r[f'out{n}']) < 1e-9
        r[f'req_ms{n}'] = dr
        r[f'gap_ms{n}'] = gap
      r['burst'] = np.mean([r[f'out{n}'] for n in ids])
      r['gap'] = np.mean([abs(r[f'gap_ms{n}']) for n in ids])
      r['id'] = i + 1
      scores[label].append(r)
    if (i + 1) % 100 == 0:
      print('Scored', i + 1, flush=True)
  fronts = {}
  for label, rows in scores.items():
    export(here / (label + '.csv'), rows)
    fronts[label] = {}
    for m in measures:
      pairs = [(r[m], r['burst']) for r in rows]
      idx = frontier(pairs)
      verify(pairs, idx)
      fronts[label][m] = idx
      print(label, m, 'nondominated', len(idx), 'IDs', [k + 1 for k in idx])
    print('burst minimum', min((r['burst'], r['id'], r['trial']) for r in rows))
  for r in scores['all']:
    i = r['id'] - 1
    assert abs(r['burst'] - (scores['early'][i]['burst'] + 2 * scores['later'][i]['burst']) / 3) < 1e-10
  assert all(
    abs(float(r['score']) - float(old['score'])) < 1e-12
    for r, old in [
      (scores['all'][previous.index(parse(o['trial']))], o)
      for f in ('../all.csv', '../refine/all.csv', '../refine/neighbors-all.csv')
      for o in csv.DictReader((here / f).open())
    ]
  )
  assert np.isclose(1 - scores['all'][0]['score'], 0.520451, atol=0.000001)
  (here / 'frontiers.json').write_text(json.dumps(fronts, indent=2))
  print('All previous case scores, step bounds, native fits and dominance checks passed')


if __name__ == '__main__':
  main()
