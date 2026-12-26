"""Offline traffic estimate for exact KV offload versus extra expert slots.

Each trial starts with the most recent pages resident, then uses LRU.
Never provides page IDs, scores, weights or any other data to the engine.
"""
from pathlib import Path
from collections import OrderedDict
from shared150 import shared, weights
import numpy as np


def kv_traffic(cap, runs):
    # Only prompt pages count. Keep the 512 output positions on the GPU.
    lru = [OrderedDict.fromkeys(range(37500-cap, 37500)) for _ in range(10)]
    result = []
    for requests in runs:
        misses = 0
        for step in requests:
            for layer, ids in zip(lru, step):
                for key in ids:
                    if key >= 37500:
                        continue
                    if key in layer:
                        layer.move_to_end(key)
                    else:
                        layer[key] = None
                        misses += 1
                while len(layer)>cap:
                    layer.popitem(last=False)
        result.append(round(misses*8192/len(requests)/1e6, 3))
    return np.array(result)


if __name__ == "__main__":
    raw = np.fromfile("results/v4-codeprior/routing.bin", np.int32)
    prior = raw[3:].reshape(40,256)/(raw[2]*8)
    runs = [np.fromfile(p, np.int32).reshape(-1,5440)[:,320:].reshape(-1,10,512).tolist()
            for p in sorted(Path("results/v2-interleave").glob("access-*"))]
    assert len(runs)==6
    for extra in (0,4,8,12,16,20,24,28):
        cap = 37500 - (int(weights.sum())*extra+81919)//81920
        expert = np.array(shared(215+extra,.999,16,prior,prior))
        kv = kv_traffic(cap,runs)
        print("extra",extra,"pages/layer",cap,"MB/step expert",expert,"KV",kv,
              "combined",np.round(kv+expert,3),flush=True)
