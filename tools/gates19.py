"""Summarize real routed gate/up projections. The samples are not serving rates."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import re
import sys


def read(filename,shapes=10):
    measures = defaultdict(list)
    layers = {}
    for l in Path(filename).read_text(encoding="utf-8-sig").splitlines():
        if not l.startswith("tiles "):
            continue
        offset,b,q,n,p,a,v = re.fullmatch(
            r"tiles offset=(\d+) b=(\d+) type=(\d+) layers=(\d+) pass=(\d+) arm=(\d+) us=([\d.]+)",l).groups()
        k = tuple(map(int,(offset,b,q,a)))
        assert len(measures[k])==int(p)
        assert layers.setdefault(int(q),int(n))==int(n)
        measures[k].append(float(v))
    assert sum(layers.values())==40 and len(measures)==shapes*2*14
    assert all(len(v)==8 for v in measures.values())
    return {k:median(v) for k,v in measures.items()},layers


def main(path):
    times, layers = read(path)
    # Observed v18 marginal policy histogram. Scalar uses a different kernel.
    weights = {2:69,3:57,4:87,6:80,8:146}
    print("Layer counts",layers)
    for q in sorted(layers):
        print("format",q,"mean us per layer and relative change by arm")
        for o in (24,96):
            print("position",o)
            base = None
            for a in range(14):
                ts = [times[o,b,q,a] for b in weights]
                cost = sum(t*w for t,w in zip(ts,weights.values()))/sum(weights.values())
                if base is None: base=cost
                print(a,round(cost,3),round(100*(cost/base-1),2),*[round(t,2) for t in ts])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    main(sys.argv[1])
