"""Phase-sensitive expert residency replay. Consume only current and previous demand."""
import json
from pathlib import Path
import sys

import numpy as np

from demand21 import read_routes
from expert13 import capacities
from intersect126 import LABEL, ROUTES, table
from opening58 import B, digest, read
from tiles94 import save


def policies():
    # The control and global per-row policy anchor phase-specific changes.
    yield "control",.999,.999,False,False
    yield "row_once",.999**8,.999,True,True
    for decay in (.999,.99,.95,.80):
        for once in (False,True):
            if decay==.999 and not once:
                continue
            yield f"bulk{int(decay*1000)}_"+("once" if once else "count"),decay,.999,once,False


def replay(seq,cap,prior,bulk_decay,regular_decay,once,per_row):
    rank = np.argsort(np.argsort(-prior,axis=1,kind="stable"),axis=1)
    resident = rank<cap[:,None]
    heat = np.float32(256*prior)
    count = np.zeros((len(seq),40),dtype=np.int64)
    for phase,part in enumerate(seq):
        for demand in part:
            width = int(demand[0].sum())//8
            # Specialize only the known input groups of eight. Short
            # remainders use the same policy as verification.
            bulk = phase%2==0 and width==8
            active = demand>0
            decay = bulk_decay if bulk else regular_decay
            if per_row:
                decay = regular_decay**width
            hits = active if once and (bulk or per_row) else demand
            heat = np.float32(heat.astype(float)*float(np.float32(decay))+hits)
            faults = (active & ~resident).sum(1)
            count[phase]+=faults
            for layer in np.flatnonzero(faults):
                free = resident[layer] & ~active[layer]
                score = np.where(free,heat[layer],np.inf)
                victims = np.argsort(score,kind="stable")[:faults[layer]]
                assert free[victims].all()
                resident[layer,victims] = False
                resident[layer] |= active[layer]
                assert resident[layer].sum()==cap[layer] and resident[layer,active[layer]].all()
    return count


def export():
    root = Path("results")/LABEL
    assert digest(ROUTES.read_bytes())==next(r["sha256"] for r in read(B/"v126-checks.csv")
                                                if r["item"]=="verification_routes")
    seq,cap,cost,budget,measured,p,h = read_routes(
        ROUTES,(root/"log.txt").read_text(),json.loads((root/"agent.json").read_bytes()),protected=0)
    prior = (p+.001*h)/1.001
    assert np.array_equal(capacities(prior,cost,budget,160),cap)
    rows = []
    for policy,*settings in policies():
        count = replay(seq,cap,prior,*settings)
        if policy=="control":
            assert np.array_equal(count[::2]+count[1::2],measured)
        for turn in range(4):
            for layer in range(40):
                rows.append(dict(policy=policy,turn=turn,layer=layer,
                                 input_fills=count[2*turn,layer],verify_fills=count[2*turn+1,layer]))
    save(127,"retention",rows)


def check():
    placement = table("placement")
    assert len(placement)==160
    data = iter(read(B/"v127-retention.csv"))
    for policy,*_ in policies():
        total = np.zeros((4,2),dtype=np.int64)
        for slot in placement:
            row = next(data)
            t = slot["turn"]
            assert (row["policy"],int(row["turn"]),int(row["layer"]))==(policy,t,slot["layer"])
            for i,name in enumerate(("input_fills","verify_fills")):
                n = int(row[name])
                assert n>=0
                if policy=="control" or (t==0 and policy!="row_once"):
                    assert n==slot[name]
                total[t,i] += n*slot["expert_bytes"]
        if policy=="control":
            baseline = total
        print(policy,"GB known, verify, total",*(round(t/1e9,5) for t in (*total.sum(0),total.sum())),
              "saved MB by turn",*(round(t/1e6,1) for t in (baseline-total).sum(1)))
    assert next(data,None) is None


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Optional: export with private session and routes.")
    if sys.argv[1:]:
        export()
    check()
