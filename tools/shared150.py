"""Simulate causal replacement. Routes are evaluated in order, never consumed by the engine."""
from policy150 import hist, trials, weights
import numpy as np


def shared(slots, decay, prior, initial=hist, heat=None, pooled=False):
    v = hist.astype(np.float32) * (prior / 1200000) if heat is None else (heat * prior).astype(np.float32)
    resident = np.argsort(np.argsort(-initial, axis=1, kind='stable'), axis=1) < slots
    if pooled:
        for a, b in ((0, 16), (16, 24), (24, 40)):
            ranks = np.argsort(np.argsort(-initial[a:b].ravel(), kind="stable"))
            resident[a:b] = (ranks < slots * (b - a)).reshape(b - a, 256)
    k = np.arange(40)[:, None]
    out = []
    for requests in trials:
        total = 0
        for a in requests:
            v *= decay
            v[k, a] += 1
            rows, cols = np.nonzero(~resident[k, a])
            total += weights[rows].sum()
            for l in np.unique(rows):
                lo, hi = (0, 16) if l < 16 else (16, 24) if l < 24 else (24, 40)
                resident[l, a[l]] = False
                cost = np.where(resident[lo:hi], v[lo:hi], np.inf)
                n = (rows == l).sum()
                victims = np.argpartition(cost.ravel(), n)[:n]
                resident[lo:hi].flat[victims] = False
                resident[l, a[l]] = True
        out.append(round(float(total/len(requests)/1e6),3))
    return out


if __name__ == '__main__':
    for n in (212, 215):
        for decay in (.995, .999):
            for prior in (16, 256):
                print(n, decay, prior, shared(n, decay, prior), flush=True)