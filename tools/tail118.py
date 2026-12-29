"""Screen a width-24 gate on the observed six-chunk route lists, without future draws."""
from collections import Counter
import route_cost
import sys

from opening58 import B, digest, read
from reuse82 import visits
from session117 import BASE
from tiles94 import save


def schedule(n):
    pairs,single,short,p,s,t = visits(n)
    quad = pairs//2
    pair = pairs%2
    triple = pair*single
    return quad,pair,single,short,triple,triple*(p-32*quad+s)


def capture():
    import numpy as np
    ref, = (r for r in read(B/"v117-checks.csv") if r["item"]=="routes")
    data = BASE.with_suffix(".bin").read_bytes()
    assert digest(data)==ref["sha256"]
    routes = np.frombuffer(data,np.uint8).reshape(40,192574,8)
    table = np.array([schedule(n) for n in range(1537)])
    records = list(route_cost.capture(BASE,117))
    route_cost.verify(records,117)
    costs = iter(records)
    for sweep in read(B/"v117-sweeps.csv"):
        start = int(sweep["start_token"])
        windows = int(sweep["chunks"])//6
        # Layers before the final staged layer run layer-major. At that
        # layer the engine completes the resident suffix for each window.
        # Infer the split from the first Q6 down and check every transition.
        ordered = [next(costs) for _ in range(windows*38)]
        first = next(i for i,r in enumerate(ordered) if r["down"]==6)
        stop,rem = divmod(first-14,windows-1)
        stop += 2
        assert rem==0 and stop==14
        split = (stop-2)*windows
        for layer in range(2,40):
            ids = routes[layer,start:start+1536*windows]
            flat = ids.reshape(windows,-1).astype(np.int32)
            flat += np.arange(windows,dtype=np.int32)[:,None]*256
            buckets = np.bincount(flat.ravel(),minlength=256*windows).reshape(windows,256)
            assert buckets.max()<=1536
            slots = table[buckets].sum(axis=1)
            assert (slots[:,4]<=np.minimum(slots[:,1],slots[:,2])).all()
            rows = (ordered[(layer-2)*windows:(layer-1)*windows] if layer<stop
                    else ordered[split+layer-stop::40-stop])
            assert len(rows)==windows
            assert all(int(r["start_token"])==start and r["down"]==(5 if layer<16 else 6) for r in rows)
            bits, = {r["gate"] for r in rows}
            q,p,s,t,triples,live = map(int,slots.sum(axis=0))
            yield dict(start=start,layer=layer,bits=bits,windows=windows,quads=q,pairs=p,
                       singles=s,tails=t,triples=triples,rows=live,
                       **{f"ns{w}":sum(r[f"gate{w}_ns"] for r in rows) for w in (32,16,8,4)})
    assert next(costs,None) is None


def check():
    for n in range(1537):
        q,p,s,t,triple,rows = schedule(n)
        assert triple==int(21<=n%32<=28)
        assert rows==triple*min(n%32,24)
        assert n==min(n,q*32)+min(max(n-32*q,0),24 if triple else p*16+s*8)+visits(n)[-1]
    history = {(int(r["start"]),int(r["layer"])):r for r in read(B/"v82-reuse.csv") if r["batch"]=="1536"}
    data = [{k:int(v) for k,v in row.items()} for row in read(B/"v118-tail.csv")]
    assert len(data)==len(history)==114
    route, = (r for r in read(B/"v117-checks.csv") if r["item"]=="routes")
    assert route in read(B/"v82-checks.csv")
    for r in data:
        ref = history.pop((r["start"],r["layer"]))
        assert r["quads"]==int(ref["potential_quads"])
        assert 2*r["quads"]+r["pairs"]==int(ref["pairs"])
        assert all(r[k]==int(ref[k]) for k in ("singles","tails","windows"))
        assert 0<r["triples"]<=min(r["pairs"],r["singles"])
        assert 21*r["triples"]<=r["rows"]<=24*r["triples"]
        assert all(r[f"ns{w}"]>0 for w in (32,16,8,4))
    for sweep in read(B/"v117-sweeps.csv"):
        start = sweep["start_token"]
        for name,widths in (("gateGrid",(32,16)),("panelProjection",(8,4))):
            shapes = [r for r in read(B/"v117-shapes.csv") if r["start_token"]==start and r["kernel"]==name]
            assert sum(int(r["elapsed_ns"]) for r in shapes)==sum(
                r[f"ns{w}"] for r in data if r["start"]==int(start) for w in widths)
    for bits in (4,5,None):
        costs = Counter()
        for r in data:
            if bits and r["bits"]!=bits:
                continue
            costs.update(r)
            costs["share"] += r["triples"]*(r["ns16"]/r["pairs"]+r["ns8"]/r["singles"])
            costs["model"] += r["triples"]*.75*r["ns32"]/r["quads"]
        print(bits,"windows, triples, routes",*(costs[k] for k in ("windows","triples","rows")))
        print("gate 32,16,8,4 summed s",*(round(costs[f"ns{w}"]/1e9,5) for w in (32,16,8,4)))
        print("proportional share, 3/4 quad price, difference s",
              *(round(ns/1e9,5) for ns in (costs["share"],costs["model"],costs["share"]-costs["model"])))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export needs the local v117 trace.")
    if sys.argv[1:]:
        save(118,"tail",list(capture()))
    check()
