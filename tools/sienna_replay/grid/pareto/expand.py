"""No stock-distance test. Use exactly the original 252 IDs, then append new settings."""

import sys
import itertools
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'refine'))
from search import base, key, parse, trials, read

here = base.here / 'pareto'
previous = sorted(set(base.grid) | trials('medium') | trials('fine') | trials('probes'))
# No dependence on preview and cutoff at gain zero: use one canonical point per ramp.
zero = {(0.0, 1.2, 0.19, r / 100) for r in [*range(6, 41, 2), 25, 45, 50, 55, 60]}
low = set(itertools.product((0.01, 0.04, 0.08), (0.45, 1.2, 1.8), (0.06, 0.19, 0.28), (0.10, 0.20, 0.35, 0.50)))
edges = set(itertools.product((0.16, 0.30), (0.45, 1.8), (0.06, 0.28), (0.10, 0.50)))
added = sorted((zero | low | edges) - set(previous))
cases = previous + added
assert previous[0] == (0.0, 1.2, 0.19, 0.20)
assert (len(previous), len(added), len(set(cases))) == (252, 144, 396)
assert all(parse(key(c)) == c and int(c[2] / 0.01) == round(100 * c[2]) for c in cases)

if __name__ == '__main__':
  for c in added:
    if (here.parent / 'refine' / (key(c) + '.npz')).exists():
      read(c)
    else:
      print(key(c).replace('_', ' '))
