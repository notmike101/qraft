"""Predict costs of variable layer sizes without exposing benchmark routes to placement."""
from pathlib import Path
import numpy as np
from shared150 import weights, shared


def allocate(signal, budget):
    # Use the same counts at initialization regardless of trial or prompt.
    # Cost and the size of a fill both scale with an expert's weight bytes.
    slots = np.full(40,8)
    left = budget - slots @ weights
    for k in np.argsort(-signal.ravel(), kind="stable"):
        layer = k // 256
        if k % 256 >= 8 and left >= weights[layer]:
            slots[layer] += 1
            left -= weights[layer]
    return slots


def main():
    header = np.fromfile(Path("results/v4-codeprior/routing.bin"),np.int32)
    prior = header[3:].reshape(40,256)/(8*header[2])
    budget = 215*weights.sum()
    print("budget",budget,"bytes")
    counts = np.sort(prior,axis=1)[:,::-1]
    sizes = allocate(counts,budget)
    for fraction in (0,.5,1,1.5,2):
        slots = np.clip(np.floor(215+fraction*(sizes-215)).astype(int),8,256)
        cost = slots @ weights
        if cost > budget:
            continue
        print("fraction",fraction,"slots",slots.tolist(),"group slots",
              [int(x.sum()) for x in np.split(slots,[16,24])],"cost",cost,
              "MB/step",shared(slots[:,None],.999,16,prior,prior),flush=True)


if __name__=="__main__":
    main()
