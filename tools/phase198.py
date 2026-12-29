"""Compare shared and phase-specific eviction scores with the v126 routing audit.

The initial assignment, geometry and expert payloads are fixed. All active rows
stay protected across the full target batch, including rejected proposals.
"""
import json
import sys

from opening58 import B, digest, read
from tiles94 import save

POLICIES = ("control","row_once","blend","split")
LABEL = "agent117-cache-intersect126"
CALIBRATION = "74a7ec982878223ec8f2cdd3fbde1a9103be0069e651a738390fdadc4aa5cebe"


def replay(seq,cap,prior,policy):
    import numpy as np

    assert policy in POLICIES
    rank = np.argsort(np.argsort(-prior,axis=1,kind="stable"),axis=1)
    live = rank<cap[:,None]
    heat = np.float32(256*prior)
    # A local score for observed tool tokens and one for verification.
    # Both begin at the same prior. Freeze the inactive score.
    local = [heat.copy(),heat.copy()]
    for phase,part in enumerate(seq):
        for step,demand in enumerate(part):
            width = int(demand[0].sum())//8
            active = demand>0
            assert width in (1,2,3,4,6,8)
            miss = (active & ~live).sum(axis=1)
            count = policy=="control"
            rate = float(np.float32(.999 if count else .999**width))
            heat = np.float32(heat.astype(float)*rate+(demand if count else active))
            score = heat
            if policy in ("blend","split"):
                # Classify by known-input vs verification dispatch, never by
                # future acceptance, route IDs, turn index or token content.
                i = phase%2
                local[i] = np.float32(local[i].astype(float)*rate+active)
                score = (heat+local[i]) if policy=="blend" else local[i]
            for layer in np.flatnonzero(miss):
                eligible = live[layer] & ~active[layer]
                victims = np.argsort(np.where(eligible,score[layer],np.inf),kind="stable")[:miss[layer]]
                assert eligible[victims].all()
                live[layer,victims] = False
                live[layer] |= active[layer]
            assert live[active].all() and np.array_equal(live.sum(axis=1),cap)
            yield phase,step,width,miss


def export(branches):
    import numpy as np
    from demand21 import ROOT, read_routes
    from expert13 import capacities
    root = ROOT/LABEL
    trace = ROOT/(LABEL+"-routes.bin")
    expected = {r["item"]:r["sha256"] for r in read(B/"v126-checks.csv")}
    assert digest(trace.read_bytes())==expected["verification_routes"]
    assert digest((ROOT/"v4-answers/routing.bin").read_bytes())==CALIBRATION
    seq,cap,cost,budget,observed,p,h = read_routes(
        trace,(root/"log.txt").read_text(),json.loads((root/"agent.json").read_bytes()),protected=0)
    prior = (p+.001*h)/1.001
    assert np.array_equal(capacities(prior,cost,budget,160),cap)
    assert len(seq)==8
    for policy in POLICIES:
        counts = {}
        fills = np.zeros((8,40),dtype=np.int64)
        first = np.zeros_like(fills)
        bursts = np.zeros_like(fills)
        for phase,step,width,miss in replay(seq,cap,prior,policy):
            fills[phase] += miss
            if step<8:
                first[phase] += miss
            bursts[phase] += (miss>0)
            turn = phase//2
            if phase%2:
                if width==1:
                    continue
                region = "verify"
            else:
                if step>=(0,75,93,93)[turn]:
                    continue
                assert width==8
                region = "known"
            key = (region,turn,width)
            if key not in counts:
                counts[key] = np.zeros((3,40),dtype=np.int64)
            counts[key][0] += 1
            counts[key][1] += miss>0
            counts[key][2] += miss
        for (region,turn,width),group in sorted(counts.items()):
            for layer,(n,cold,total) in enumerate(group.T):
                branches.append(dict(policy=policy,phase=region,turn=turn,width=width,layer=layer,
                                     calls=n,cold=cold,fills=total))
        if policy=="control":
            assert np.array_equal(fills[::2]+fills[1::2],observed)
        for turn in range(4):
            for layer in range(40):
                row = dict(policy=policy,turn=turn,layer=layer)
                for i,name in enumerate(("input","verify")):
                    key = (2*turn+i,layer)
                    row[name+"_fills"] = int(fills[key])
                    row[name+"_first8"] = int(first[key])
                    row[name+"_cold"] = int(bursts[key])
                yield row


def check_branches():
    # Only count the complete "known input" ranges. Turn 3 has an extra
    # width-eight batch after its 93 groups that is outside the NVTX range.
    from collections import Counter
    data = read(B/"v198-branches.csv")
    controls = [r for r in data if r["policy"]=="control"]
    for v in (147,192):
        refs = [r for r in read(B/"v196-joins.csv") if int(r["version"])==v]
        assert len(refs)==len(controls)==920
        for ref,r in zip(refs,controls,strict=True):
            assert all(r[k]==ref[k] for k in ("phase","turn","width","layer","calls"))
            assert r["cold"]==ref["late_50us"],(ref,r)
    rows = iter(data)
    for policy in POLICIES:
        totals = Counter()
        for ref in controls:
            row = next(rows)
            assert row["policy"]==policy and all(row[k]==ref[k] for k in ("phase","turn","width","layer","calls"))
            n,cold,fills = [int(row[k]) for k in ("calls","cold","fills")]
            assert 0<=cold<=n and cold<=fills<=cold*int(row["width"])*8
            for k in ("calls","cold","fills"):
                totals[row["phase"],k] += int(row[k])
        assert totals["known","calls"]==10440 and totals["verify","calls"]==59400
        print(policy,"known and multi-position verify cold calls / fills",
              *(totals[p,k] for p in ("known","verify") for k in ("cold","fills")))
    assert next(rows,None) is None


def check():
    slots = read(B/"v126-placement.csv")
    prior = {(r["policy"],int(r["turn"]),int(r["layer"])):r for r in read(B/"v127-retention.csv")}
    steps = read(B/"v126-intersections.csv")
    assert len(slots)==160
    rows = iter(read(B/"v198-phase.csv"))
    for policy in POLICIES:
        totals = []
        for turn in range(4):
            sums = [0]*6
            calls = [sum(r["phase"]==name and int(r["turn"])==turn for r in steps)
                     for name in ("input","verify")]
            for layer in range(40):
                r = next(rows)
                slot = slots[40*turn+layer]
                assert (int(slot["turn"]),int(slot["layer"]))==(turn,layer)
                assert (r["policy"],int(r["turn"]),int(r["layer"]))==(policy,turn,layer)
                for i,name in enumerate(("input","verify")):
                    n,early,cold = [int(r[name+"_"+k]) for k in ("fills","first8","cold")]
                    assert 0<=early<=n and 0<=cold<=calls[i] and cold<=n<=64*cold
                    if policy in ("control","row_once") or turn==0:
                        ref = policy if policy=="control" else "row_once"
                        assert n==int(prior[ref,turn,layer][name+"_fills"])
                    sums[i] += n*int(slot["expert_bytes"])
                    sums[2+i] += early*int(slot["expert_bytes"])
                    sums[4+i] += cold
            totals.append(sums)
        print(policy,"requested GB, first-eight MB, cold layer calls by phase")
        for turn,row in enumerate(totals):
            print(turn,*(round(v/1e9,6) for v in row[:2]),*(round(v/1e6,2) for v in row[2:4]),*row[4:])
        total = list(map(sum,zip(*totals)))
        print("all",total,sum(total[:2]))
    assert next(rows,None) is None


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export needs the frozen route trace and prior.")
    if sys.argv[1:]:
        branches = []
        save(198,"phase",list(export(branches)))
        save(198,"branches",branches)
    check()
    check_branches()
