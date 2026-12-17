"""20 Hz screening and spectrum helpers from the original comparison."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as sw

DT = 0.05
bands = {'slow': (0.15, 0.35), 'fast': (0.8, 1.2)}


def take(x, t):
  return x[(np.searchsorted(x[:, 0], t, 'right') - 1).clip(0)]


def runs(m):
  e = np.diff(np.r_[False, m, False].astype(int))
  return list(zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1), strict=True))


def spectrum(vals):
  n = len(vals)
  idx = np.arange(n) - (n - 1) / 2
  y = vals - vals.mean(0) - np.outer(idx, idx @ vals / (idx @ idx))
  win = np.hanning(n)
  spec = 2 * abs(np.fft.rfft(y * win[:, None], axis=0)) ** 2 / (n * sum(win**2))
  f = np.fft.rfftfreq(n, DT)
  return {name: np.sqrt(spec[(f >= lo - 1e-9) & (f <= hi + 1e-9)].sum(0)) for name, (lo, hi) in bands.items()}


def fits(y, body, n):
  # All 3-s windows on a .10s grid. Direct linear detrending and sinusoid fits, no acausal bandpass at an event.
  u = np.arange(n) / 20.0
  center = u - u.mean()
  L = np.column_stack([np.ones(n), center])
  resid = np.eye(n) - L @ np.linalg.pinv(L)
  freqs = np.arange(10, 33) / 20  # .5..1.6 Hz; only keep .8..1.2 winners later
  bases = []
  betas = []
  for f in freqs:
    D = resid @ np.column_stack([np.sin(u * 2 * np.pi * f), np.cos(u * 2 * np.pi * f)])
    Q, _ = np.linalg.qr(D)
    bases.extend(Q.T)
    betas.append(np.linalg.pinv(D).T)
  Q = np.array(bases).T
  A = np.column_stack(betas)
  outputs = []
  for k in range(0, len(y) - n + 1, 20000):
    # chunks start on whole stride; windows can extend beyond chunk end, but not route end
    Y = sw(y[k : k + 20000 + n - 2], n)[::2].copy()
    Z = sw(body[k : k + 20000 + n - 2], n)[::2].copy()
    N = len(Y)
    iy = np.arange(N)
    Y = Y @ resid
    Z = np.nan_to_num(Z) @ resid
    ssY = np.sum(Y**2, axis=1)
    ssZ = np.sum(Z**2, axis=1)
    pY = np.sum((Y @ Q).reshape((N, -1, 2)) ** 2, axis=2)
    best = pY.argmax(1)
    pZ = np.sum((Z @ Q).reshape(N, -1, 2)[iy, best] ** 2, axis=1)
    ya = np.linalg.norm((Y @ A).reshape(N, -1, 2)[iy, best], axis=1)
    za = np.linalg.norm((Z @ A).reshape(N, -1, 2)[iy, best], axis=1)
    outputs.append(np.column_stack((k + iy * 2, freqs[best], ya, za, pY[iy, best] / np.maximum(ssY, 1e-12), pZ / np.maximum(ssZ, 1e-12))))
  return np.concatenate(outputs)
