"""Replay layer capacity changes priced from the opening alone, with the original eviction rule."""
import json
from pathlib import Path
import sys

import numpy as np

from demand21 import read_routes
from expert13 import capacities
from intersect126 import LABEL, ROUTES, table
from opening58 import B, digest, read
from retention127 import replay
from tiles94 import save


def groups(cost):
    # Do not move slots across host/device placement or across expert sizes.
    for host in (True,False):
        for size in np.unique(cost):
            ix = np.flatnonzero((cost==size) & ((np.arange(40)<13)==host))
            if len(ix):
                yield ix


def redistribute(cap,cost,pressure,limit):
    """Pair the highest uncovered mass with the lowest in each pool. Keep inner rankings."""
    result = cap.copy()
    for ix in groups(cost):
        order = ix[np.argsort(pressure[ix],kind="stable")]
        for lo,hi in zip(order[:len(ix)//2],order[::-1]):
            if pressure[lo]==pressure[hi]:
                break
            shift = min(limit,cap[lo]-160,256-cap[hi])
            result[lo] -= shift
            result[hi] += shift
        assert result[ix].sum()==cap[ix].sum()
    assert np.all((160<=result)&(result<=256)) and result@cost==cap@cost
    return result


def plans(cap,cost,pressure):
    for limit in (0,4,8,16):
        yield limit,redistribute(cap,cost,pressure,limit)


def export():
    root = Path("results")/LABEL
    log = (root/"log.txt").read_text()
    assert "host_layers=13" in log.split()
    checks = {r["item"]:r["sha256"] for r in read(B/"v126-checks.csv")}
    assert digest(ROUTES.read_bytes())==checks["verification_routes"]
    assert checks["draws"]==next(r["sha256"] for r in read(B/"v154-checks.csv") if r["item"]=="draws")
    seq,cap,cost,budget,measured,p,h = read_routes(
        ROUTES,log,json.loads((root/"agent.json").read_bytes()),protected=0)
    prior = (p+.001*h)/1.001
    assert np.array_equal(capacities(prior,cost,budget,160),cap)
    rank = np.argsort(np.argsort(-prior,axis=1,kind="stable"),axis=1)
    # Count assigned prompt ranks outside the initial resident set. No generation data.
    pressure = np.rint(192574*8*np.sum(h*(rank>=cap[:,None]),axis=1)).astype(np.int64)
    candidates = list(plans(cap,cost,pressure))
    rows = []
    for limit,slots in candidates:
        count = replay(seq,slots,prior,.999,.999,False,False)
        if not limit:
            assert np.array_equal(count[::2]+count[1::2],measured)
        for t in range(4):
            for l in range(40):
                rows.append(dict(limit=limit,turn=t,layer=l,uncovered=pressure[l],slots=slots[l],
                                 input_fills=count[2*t,l],verify_fills=count[2*t+1,l]))
    save(155,"placement",rows)


def check():
    ref = table("placement")
    data = read(B/"v155-placement.csv")
    assert len(ref)==160 and len(data)==640
    pressure = np.array([int(r["uncovered"]) for r in data[:40]])
    assert np.all((pressure>=0)&(pressure<=192574*8))
    cap = np.array([r["capacity"] for r in ref[:40]])
    cost = np.array([r["expert_bytes"] for r in ref[:40]])
    assert cap@cost==17225211904
    rows = iter(data)
    for limit,slots in plans(cap,cost,pressure):
        totals = np.zeros((4,2),dtype=np.int64)
        for r in ref:
            item = {k:int(x) for k,x in next(rows).items()}
            t,l = r["turn"],r["layer"]
            assert (item["limit"],item["turn"],item["layer"])==(limit,t,l)
            assert item["slots"]==slots[l] and item["uncovered"]==pressure[l]
            for i,k in enumerate(("input_fills","verify_fills")):
                assert item[k]>=0 and (t or i or not item[k])
                if slots[l]==cap[l]:
                    assert item[k]==r[k]
                totals[t,i] += item[k]*cost[l]
        if not limit:
            base = totals
            assert base.sum()==18773786624
        print(limit,"moved",int(abs(slots-cap).sum()//2),"GB input, verification, total",
              *(round(n/1e9,6) for n in (*totals.sum(0),totals.sum())),
              "saved MB per turn",*(round(n/1e6,3) for n in (base-totals).sum(1)))
    assert next(rows,None) is None


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export requires the private v126 session.")
    if sys.argv[1:]:
        export()
    check()
