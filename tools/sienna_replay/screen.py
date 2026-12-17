from pathlib import Path
import os
import numpy as np
from signals import fits, take, runs as runs

os.chdir(Path(__file__).resolve().parent / 'work')


def rd(n, w):
  x = np.fromfile(n + '.bin').reshape(-1, w)
  return x[np.argsort(x[:, 0], kind='stable')]


c0 = rd('ctrl', 10)
s0 = rd('cs', 7)
u0 = rd('cc', 5)
o0 = rd('co', 3)
m0 = rd('model', 14)
delay = rd('delay', 4)
f0 = rd('frame', 4)


# Report elapsed seconds rather than local timestamps.
def clock(u):
  return round((u - c0[0, 0]) * 1e-9, 2)


t = np.arange(c0[0, 0] + 1e9, c0[-1, 0], 5e7)
s = take(s0, t)
c = take(c0, t)
u = take(u0, t)
o = take(o0, t)
m = take(m0, c[:, 5])
v = s[:, 2]
mph = v / 0.44704
hi = mph >= 70
fresh = (c[:, 5] == m[:, 0]) & np.isfinite(u[:, 3])
for a, age in [(s, 0.035), (c, 0.035), (u, 0.035), (o, 0.035), (m, 0.14)]:
  fresh &= (a[:, 1] == 1) & (a[:, 0] <= t) & ((t - a[:, 0]) <= age * 1e9)
active = (u[:, 2] == 1) & (c[:, 3] == 1)
lane = (s[:, 6] != 0) | (m[:, 3] != 0)
valid = hi & fresh & active & ~lane
clean = valid & (s[:, 5] == 0)
rawgood = (s0[:, 5] == 0) & (s0[:, 6] == 0) & (s0[:, 1] == 1) & (s0[:, 2] >= 70 * 0.44704)
lastbad = np.maximum.accumulate(np.where(rawgood, 0, s0[:, 0]))
clean &= take(np.column_stack([s0[:, 0], lastbad]), t)[:, 1] < t - 5e7
q = m[:, 2] * v * v
target = c[:, 6]
wheel = s[:, 3]
body = u[:, 3] * v
drv = s[:, 4]
sent = o[:, 2]
request = u[:, 4]
W = [m[:, 8] - m[:, 7], m[:, 11] - m[:, 10]]
offset = [m[:, 6] - (m[:, 7] + m[:, 8]) / 2, m[:, 9] - (m[:, 10] + m[:, 11]) / 2]
clear = [w / 2 - abs(a) for w, a in zip(W, offset, strict=True)]
both = (np.min(m[:, 4:6], axis=1) >= 0.65) & (W[0] > 2.6) & (W[0] < 5.0) & (W[1] > 2.6) & (W[1] < 5.0)


def pct(a):
  return np.round(np.nanpercentile(a, [0, 5, 50, 95, 100]), 3) if len(a) else []


print(
  'elapsed',
  clock(t[0]),
  clock(t[-1]),
  'version',
  np.unique(c[active, 2]),
  'mph',
  pct(mph[hi]),
  'seconds high,active,fresh,unsignaled,clean',
  *[round(i.sum() / 20, 2) for i in [hi, hi & active, hi & active & fresh, valid, clean]],
  'delay',
  pct(delay[:, 2]),
  'book',
  Path('book.bin').exists(),
)
print('consumed exact', np.mean(c[hi & active, 5] == m[hi & active, 0]))
print('both credible sec', sum(both & clean) / 20, 'probs', pct(m[clean, 4]), pct(m[clean, 5]))
print('width', *[pct(e[clean]) for e in W], 'offset', *[pct(e[both & clean]) for e in offset], 'centerline clearance', *[pct(e[both & clean]) for e in clear])
fit = fits(wheel, body, 60)
i = fit[:, 0].astype(int)
freq, wa, ba, wr, br = fit[:, 1:].T
p = np.r_[0, np.cumsum(~clean)]
good = p[i] == p[i + 60]
qual = good & (freq >= 0.8) & (freq <= 1.2) & (wa >= 0.4) & (ba >= 0.12) & (wr >= 0.5) & (br >= 0.5)
groups = []
for j in np.flatnonzero(qual):
  if groups and i[j] <= i[groups[-1][-1]] + 60 and p[i[j]] == p[i[groups[-1][-1]]]:
    groups[-1].append(j)
  else:
    groups.append([j])
print('3s wheel+body 0.8-1.2Hz groups', len(groups))


def amp(x, f):
  z = np.arange(len(x)) * 0.05
  return np.linalg.norm(np.linalg.lstsq(np.c_[np.ones(len(x)), z, np.cos(z * f * 2 * np.pi), np.sin(z * f * 2 * np.pi)], x, rcond=None)[0][2:])


def info(tag, k, n=60, f=1):
  sl = slice(k, k + n)
  tj = m[k + n // 2, 13]
  j = np.argmin(abs(f0[:, 1] - tj))
  return (
    tag,
    clock(t[k]),
    round(mph[sl].mean(), 1),
    'shifted-path-range',
    *[round(np.ptp(d[sl]), 2) for d in offset],
    'mincenter-clear',
    *[round(min(d[sl]), 2) for d in clear],
    'minprob',
    round(m[sl, 4:6].min(), 2),
    'freq',
    round(f, 2),
    'amps:model/target/meas/req/sent/wheel/body',
    *[round(amp(d[sl], f), 3) for d in [q, target, c[:, 7], request, sent, wheel, body]],
    'maxdriver',
    round(max(abs(drv[sl])), 1),
    'frame',
    tuple(f0[j, 2:].astype(int)),
  )


for g in sorted(groups, key=lambda g: -max(ba[g]))[:12]:
  j = max(g, key=lambda l: ba[l])
  print(info('burst', i[j], 60, freq[j]))
for n, d in enumerate(clear):
  ok = both & clean
  z = np.where(ok, d, np.inf)
  last = []
  for k in np.argsort(z):
    if not np.isfinite(z[k]):
      break
    if all(abs(k - j) > 200 for j in last):
      last.append(k)
      print('closest', n, round(z[k], 2), info('centered', max(0, k - 30)))
      if len(last) >= 4:
        break
print(
  '70+ press seconds',
  sum(valid & (s[:, 5] != 0)) / 20,
  'lat drops while high',
  [(clock(t[k]), round(mph[k], 1)) for k in np.flatnonzero(hi[1:] & active[:-1] & ~active[1:]) + 1],
)
