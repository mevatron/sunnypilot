"""Compare the checkout to the pinned stock controller and Trial 003 on the same inputs."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np

here = Path(__file__).resolve().parent
work = here / 'work'


def replay(*args):
  subprocess.run([sys.executable, here / 'replay.py', *args], check=True)


if __name__ == '__main__':
  os.umask(0o077)
  replay('off')
  replay('grid', '--trial', '0', '1.2', '0.19', '0.30')
  with np.load(work / 'off.npz') as stock, np.load(work / 'grid/0.00_1.2_0.19_0.30.npz') as trial:
    assert not np.array_equal(stock['co'], trial['co']), 'No observable difference between reference cases on this input'
    for mode, requested, limited in [('branch', trial['request'], trial['co']), ('control', stock['out'][:, 0], stock['co'])]:
      replay(mode)
      with np.load(work / (mode + '.npz')) as result:
        np.testing.assert_array_equal(result['out'][:, 0], requested)
        np.testing.assert_array_equal(result['co'], limited)
        print(mode, len(requested), 'requests and', len(limited), 'limited commands matched exactly')
