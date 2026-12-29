"""Count actual overlap and reproduce expert fills. No trace affects live decisions."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from compare16 import process
from compare18 import compare
from demand21 import read_routes
from expert13 import capacities, simulate
from isa121 import BINARY
from opening58 import B, digest, read
from tiles94 import save


SOURCE = "agent117-cache-keep121"
LABEL = "agent117-cache-intersect126"
ROUTES = Path("results")/(LABEL+"-routes.bin")
DRAWS = Path("results")/(LABEL+"-draws.csv")


def capture():
    ref,old = process(SOURCE)
    root,meta = process(LABEL)
    assert old["sha256"]==meta["sha256"]==BINARY
    extra = ["--audit-draws",str(DRAWS),"--audit-experts",str(ROUTES)]
    args = meta["args"][1:]
    i = args.index("--audit-draws")
    assert args[i:i+4]==extra
    del args[i:i+4]
    pos = args.index("--agent-session")+1
    args[pos] = old["args"][1:][pos]
    assert args==old["args"][1:]
    compare([SOURCE,LABEL],True,extra,draft_rows={SOURCE:26624,LABEL:26624})
    proof = {r["item"]:r for r in read(B/"v121-checks.csv")}
    assert digest(DRAWS.read_bytes())==proof["draws"]["sha256"]
    old_case,case = [json.loads((p/"agent.json").read_bytes()) for p in (ref,root)]
    assert case["input_tokens"]==192574 and case["source_files"]==74 and case["protected_per_layer"]==0
    for a,b in zip(old_case["turns"],case["turns"],strict=True):
        assert b["passed"] and b["free_MiB"]>=640
        for k in ("input","cached","occupied","visible","accepted","proposed","rounds","eos",
                  "misses","expert_bytes","kv_bytes"):
            assert a[k]==b[k],k
    seq,cap,cost,budget,observed,p,h = read_routes(
        ROUTES,(root/"log.txt").read_text(),case,protected=0)
    prior = (p+.001*h)/1.001
    assert np.array_equal(capacities(prior,cost,budget,160),cap)
    rows = []
    steps = Counter()

    def observe(part,w,miss):
        turn,mode = divmod(part,2)
        n = int(w[0].sum())//8
        distinct = (w>0).sum(1)
        assert (distinct>=8).all() and (distinct<=8*n).all()
        item = dict(turn=turn,phase="verify" if mode else "input",step=steps[part],width=n,
                    distinct=int(distinct.sum()),unique_bytes=int(distinct@cost),
                    separate_bytes=n*8*int(cost.sum()),fills=int(miss.sum()),fill_bytes=int(miss@cost),
                    cold_layers=int((miss>0).sum()))
        steps[part]+=1
        # Two positions have at most eight common experts at each layer.
        for shared in range(9):
            item[f"layers_{shared}"] = int((distinct==16-shared).sum()) if n==2 else 0
        rows.append(item)

    faults = simulate(seq,cap,prior,0,observe=observe)
    assert np.array_equal(faults[::2]+faults[1::2],observed)
    per_layer = []
    for turn in range(4):
        for layer in range(40):
            dual = [16-int(np.count_nonzero(w[layer])) for w in seq[turn*2+1] if w[layer].sum()==16]
            per_layer.append(dict(turn=turn,layer=layer,capacity=int(cap[layer]),expert_bytes=int(cost[layer]),
                                  input_fills=int(faults[turn*2,layer]),verify_fills=int(faults[turn*2+1,layer]),
                                  shared=sum(dual),disjoint=dual.count(0)))
    save(126,"intersections",rows)
    save(126,"placement",per_layer)
    save(126,"checks",[dict(item=k,sha256=v) for k,v in (
        ("engine",BINARY),("draws",proof["draws"]["sha256"]),("verification_routes",digest(ROUTES.read_bytes())))])


def table(name):
    return [{k:v if k=="phase" else int(v) for k,v in r.items()} for r in read(B/f"v126-{name}.csv")]


def check():
    checks = {r["item"]:r["sha256"] for r in read(B/"v126-checks.csv")}
    assert checks["engine"]==BINARY and len(checks["verification_routes"])==64
    assert checks["draws"]==next(r["sha256"] for r in read(B/"v121-checks.csv") if r["item"]=="draws")
    rows,slots = table("intersections"),table("placement")
    trial = [r for r in read(B/"v121-trials.csv") if r["label"]==SOURCE]
    targets = read(B/"v121-targets.csv")
    assert len(trial)==4 and len(slots)==160
    assert [(r["turn"],i,r["width"]) for i,r in enumerate(r for r in rows if r["phase"]=="verify")]==[
        tuple(int(t[k]) for k in ("turn","step","width")) for t in targets]
    assert [(r["turn"],r["layer"]) for r in slots]==[(i,j) for i in range(4) for j in range(40)]
    assert all(0<=r["turn"]<4 and r["phase"] in ("input","verify") for r in rows)
    for turn,t in enumerate(trial):
        part = [r for r in rows if r["turn"]==turn]
        layers = slots[turn*40:turn*40+40]
        assert sum(r["capacity"] for r in layers)==8243
        assert sum(r["capacity"]*r["expert_bytes"] for r in layers)==17225211904
        assert sum(r["fill_bytes"] for r in part)==int(t["expert_bytes"])
        for phase in ("input","verify"):
            batch = [r for r in part if r["phase"]==phase]
            assert [r["step"] for r in batch]==list(range(len(batch)))
            positions = int(t["rounds"])+int(t["proposals"]) if phase=="verify" else (0,607,747,752)[turn]
            assert sum(r["width"] for r in batch)==positions
            key = phase+"_fills"
            assert sum(r[key] for r in layers)==sum(r["fills"] for r in batch)
            assert sum(r[key]*r["expert_bytes"] for r in layers)==sum(r["fill_bytes"] for r in batch)
        dual = [r for r in part if r["phase"]=="verify" and r["width"]==2]
        assert sum(r["disjoint"] for r in layers)==sum(r["layers_0"] for r in dual)
        assert sum(r["shared"] for r in layers)==sum(640-r["distinct"] for r in dual)
        for r in part:
            n = r["width"]
            assert n in (1,2,3,4,6,8) and 320<=r["distinct"]<=320*n
            assert r["separate_bytes"]==8*n*sum(l["expert_bytes"] for l in layers)
            assert 0<=r["cold_layers"]<=min(40,r["fills"]) and 0<=r["fill_bytes"]<=r["unique_bytes"]<=r["separate_bytes"]
            hist = [r[f"layers_{k}"] for k in range(9)]
            if n==2:
                assert sum(hist)==40 and sum(k*c for k,c in enumerate(hist))==640-r["distinct"]
            else:
                assert not any(hist)
    for phase in ("input","verify"):
        for n in (1,2,3,4,6,8):
            group = [r for r in rows if r["phase"]==phase and r["width"]==n]
            if not group:
                continue
            def total(k):
                return sum(r[k] for r in group)
            print(phase,n,len(group),"distinct/layer, logical GB separate/unique, fills, fill GB, cold layers, no-fill rounds",
                  round(total("distinct")/len(group)/40,3),round(total("separate_bytes")/1e9,4),
                  round(total("unique_bytes")/1e9,4),total("fills"),round(total("fill_bytes")/1e9,4),
                  total("cold_layers"),sum(r["fills"]==0 for r in group))
            if n==2:
                print("layers by shared experts",[total(f"layers_{k}") for k in range(9)])


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Optional: export with private session and routes.")
    if sys.argv[1:]:
        capture()
    check()
