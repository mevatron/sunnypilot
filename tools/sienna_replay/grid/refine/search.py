"""Local search around stock-v1 grid standouts. All scoring is on simulated commands, not wheel motion."""

from pathlib import Path
import itertools
import sys
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
import score as base

here = base.here / 'refine'

seeds = [(0.20, 0.90, 0.12, 0.20), (0.20, 1.20, 0.12, 0.20)]


def key(c):
  return '_'.join(f'{v:.2f}' for v in c)


def parse(s):
  return tuple(map(float, s.split('_')))


def trials(stage):
  if stage == 'medium':
    centers, steps = seeds, (4, 10, 3, 2)
  elif stage in ('fine', 'probes'):
    lock = 'medium.lock' if stage == 'fine' else 'fine.lock'
    centers = [parse(s) for s in (here / lock).read_text().split()]
    steps = (2, 5, 1, 1)
  else:
    raise ValueError(stage)
  assert len(centers) == 2
  cases = set()
  for center in centers:
    for offsets in itertools.product((-1, 0, 1), repeat=4):
      # Center, all single-axis and pair changes; add the 16 four-axis corners at the final resolution.
      if stage == 'probes' and offsets.count(0) != 3:
        continue
      if offsets.count(0) < 2 and not (stage == 'fine' and 0 not in offsets):
        continue
      c = tuple((round(100 * v) + step * j) / 100 for v, step, j in zip(center, steps, offsets, strict=True))
      assert parse(key(c)) == c and int(c[2] / 0.01) == round(c[2] * 100)
      cases.add(c)
  return cases


def read(c):
  if c in base.grid:
    return base.read(c)
  with np.load(here / (key(c) + '.npz')) as f:
    assert np.array_equal(f['trial'], c)
    return f['request'], f['co']


if __name__ == '__main__':
  for c in sorted(trials(sys.argv[1])):
    if c not in base.grid and not (here / (key(c) + '.npz')).exists():
      print(key(c).replace('_', ' '))
    else:
      read(c)
