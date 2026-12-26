"""Profile a previously validated v60 agent run. Keep raw routes and report files private."""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

from opening58 import B, digest, process, read, sweeps
from session59 import idle, record, verify_trace
from trials60 import BINARY, validate
from zip60 import save

SOURCE = "agent60-cache-zip60"
BASE = Path("profiles/v60-session")
EXE = Path("build/v4-v60-session.exe")
ROUTES = BASE.with_suffix(".bin")


def options():
    _, meta = process(SOURCE)
    assert meta["sha256"] == BINARY
    args = meta["args"][1:]
    assert args[args.index("--runs")+1]=="4" and "--zip-q8" in args
    return [*args, "--audit-experts", str(ROUTES)]


def capture():
    idle()
    validate(SOURCE,True,True)
    record(SOURCE,BINARY,EXE,BASE,__file__,options())


def aggregate_targets(db,seq,requests):
    from session59 import extract_targets
    # The journal includes graphs for known inputs. Skip their requests while
    # aligning the generation-only target NVTX ranges to replayed bank fills.
    cursor = 0
    live, observed = [], []
    for i,part in enumerate(seq):
        if i%2:
            live.extend((i//2,int(w[0].sum())//8) for w in part)
            observed.extend(requests[cursor:cursor+len(part)])
        cursor += len(part)
    assert cursor==len(requests)
    nodes = extract_targets(db,live)
    bins = {}
    for r,(misses,payload,cold) in zip(nodes,observed,strict=True):
        key = r["turn"],r["width"],"0" if not misses else "1-4" if misses<=4 else "5+"
        entry = bins.setdefault(key, Counter())
        entry.update(rounds=1,misses=misses,payload=payload,first_bytes=cold)
        for field in ("target_ns","busy_ns","copy_ns","gate_overlap_ns","fill_ns","gate_ns","input_ns"):
            entry[field] += r[field]
    save("costs",[dict(turn=t,width=w,miss_bucket=b,**counts) for (t,w,b),counts in sorted(bins.items())])


def known_work(seq,sizes):
    """Count distinct expert matrices when neighboring known-input batches share weights."""
    import numpy as np
    rows = []
    for turn,bulk in enumerate((600,744,744),1):
        # The final verification block must produce logits. Keep that tail separate.
        stream = seq[2*turn][:bulk//8]
        assert len(stream)==bulk//8 and np.all(stream.sum(2)==64)
        for groups in (1,2,4,8,16):
            batches = [stream[i:i+groups].sum(0) for i in range(0,len(stream),groups)]
            # At most one evaluation per position and expert. No token is dropped.
            assert all(np.max(b)<=8*groups for b in batches)
            touches = np.stack(batches)
            def volume(block):
                return int(block.sum(axis=(0,2))@sizes)
            rows.append(dict(turn=turn,positions=bulk,window=8*groups,groups=len(batches),
                             raw_bytes=volume(touches),quad_bytes=volume((touches+3)//4),
                             unique_bytes=volume(touches>0)))
    save("known-work",rows)


def replay(db,log):
    from demand21 import read_routes
    from expert13 import capacities, simulate
    from placement54 import split
    import numpy as np

    root, _ = process(SOURCE)
    report = json.loads((root/"agent.json").read_bytes())
    seq, cap, sizes, budget, expected, prior, prefix = read_routes(ROUTES,log,report)
    ranks = (prior + .001*prefix)/1.001
    assert np.array_equal(capacities(ranks,sizes,budget,160),cap)
    assert np.all(cap>=160) and cap.sum()==8243
    known_work(seq,sizes)
    classes, requests = split(seq,cap,ranks,sizes)
    baseline = classes.sum(1)
    assert np.array_equal(baseline[::2]+baseline[1::2],expected)
    rows = []
    for i,part in enumerate(seq):
        for layer in range(40):
            first, evicted, repeated = classes[i,:,layer]
            rows.append(dict(turn=i//2,phase="generation" if i%2 else "input",layer=layer,
                             rounds=len(part),slots=cap[layer],expert_bytes=sizes[layer],
                             first_cold=first,first_evicted=evicted,repeated=repeated,
                             misses=baseline[i,layer]))
    save("misses",rows)
    # A single causal rule runs through all eight phases with no reinitialization.
    # Alternative schedules and initial placements see the same logical routes.
    policies = []
    def store(label, faults, slots):
        assert faults.shape == baseline.shape
        assert int(slots@sizes) <= budget and min(slots)>=160
        for i in range(len(seq)):
            policies.append(dict(policy=label,turn=i//2,phase="generation" if i%2 else "input",
                                 slots=slots.sum(),unused=budget-int(slots@sizes),
                                 misses=faults[i].sum(),bytes=int(faults[i]@sizes)))
    store("current",baseline,cap)
    for keep in (0,32,64):
        store(f"keep-{keep}",simulate(seq,cap,ranks,keep),cap)
    for decay in (.985,.995,.9995,1.):
        store(f"decay-{decay}",simulate(seq,cap,ranks,96,decay),cap)
    for weight in (0.,.01,.1,.5):
        score = (prior+weight*prefix)/(1+weight)
        slots = capacities(score,sizes,budget,160)
        store(f"prefix-{weight}",simulate(seq,slots,score,96),slots)
    store("lru",simulate(seq,cap,ranks,96,lru=True),cap)
    for weight in (.25,1.,4.):
        store(f"recency-{weight}",recency(seq,cap,ranks,weight),cap)
    save("policies",policies)
    aggregate_targets(db,seq,requests)


def recency(seq,cap,ranks,weight):
    """Combine the normal heat with a faster-decaying count of recent active batches."""
    import numpy as np
    rank = np.argsort(np.argsort(-ranks,axis=1,kind="stable"),axis=1)
    slots = rank < cap[:,None]
    keep = rank < 96
    heat = (ranks*256).astype(np.float32)
    recent = np.zeros_like(heat)
    misses = np.zeros((len(seq),40),dtype=int)
    for i,part in enumerate(seq):
        for requests in part:
            active = requests>0
            heat = (heat.astype(float)*float(np.float32(.999))+requests).astype(np.float32)
            recent = (recent.astype(float)*float(np.float32(.95))+active).astype(np.float32)
            count = (active & ~slots).sum(1)
            misses[i] += count
            for l in np.flatnonzero(count):
                free = slots[l] & ~keep[l] & ~active[l]
                score = np.where(free,heat[l]+weight*recent[l],np.inf)
                drop = np.argsort(score,kind="stable")[:count[l]]
                assert np.isfinite(score[drop]).all()
                slots[l,drop] = False
                slots[l] |= active[l]
                assert slots[l].sum()==cap[l] and np.all(slots[l,keep[l]])
    return misses


def export():
    uri = BASE.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        log = verify_trace(db,SOURCE,BINARY,EXE,BASE,__file__,options())
        assert "zip_q8=1" in log
        summary, shapes = sweeps(db,log)
        save("sweeps",summary)
        save("shapes",shapes)
        replay(db,log)


def check():
    chunks = read(B/"v60-sweeps.csv")
    shapes = read(B/"v60-shapes.csv")
    assert [int(r["chunks"]) for r in chunks]==[269,248,171,63]
    totals = Counter()
    costs = Counter()
    for row in chunks:
        part = [r for r in shapes if r["start_token"]==row["start_token"]]
        d = {k:int(v) for k,v in row.items()}
        assert d["calls"]==sum(int(r["calls"]) for r in part)
        assert d["summed_ns"]==sum(int(r["elapsed_ns"]) for r in part)
        assert d["h2d_ns"]==d["h2d_outside_ns"]+d["h2d_overlap_ns"]
        assert d["span_ns"]==sum(d[k] for k in ("busy_ns","h2d_outside_ns","other_copy_only_ns","neither_ns"))
        totals.update(d)
        calls = Counter()
        for r in part:
            calls[r["kernel"]] += int(r["calls"])
            costs[r["kernel"]] += int(r["elapsed_ns"])
        assert calls["zipPositions"]==calls["zippedPrompt"]==80*d["chunks"]
    assert len(shapes)==len({(r["start_token"],r["kernel"],r["grid_x"],r["grid_y"],r["grid_z"],r["block_x"])
                            for r in shapes})
    print("sweeps s, busy s, H2D GB, H2D s, overlapping s, outside s",
          *(round(totals[k]/1e9,4) for k in ("span_ns","busy_ns","h2d_bytes","h2d_ns",
                                            "h2d_overlap_ns","h2d_outside_ns")))
    print("zipped with preparation s",round((costs["zipPositions"]+costs["zippedPrompt"])/1e9,4),
          "preparation s",round(costs["zipPositions"]/1e9,4))
    print("sweep costs s",[(k,round(v/1e9,3)) for k,v in costs.most_common(9)])
    misses = read(B/"v60-misses.csv")
    policies = read(B/"v60-policies.csv")
    reference = [r for r in read(B/"v60-trials.csv") if r["label"]==SOURCE]
    assert len(misses)==320 and len(policies)==16*8 and len(reference)==4
    entries = [(str(i),p) for i in range(4) for p in ("input","generation")]
    current = [r for r in policies if r["policy"]=="current"]
    for i,trial in enumerate(reference):
        assert sum(int(r["bytes"]) for r in current if int(r["turn"])==i)==int(trial["expert_bytes"])
    for r in current:
        group = [m for m in misses if (r["turn"],r["phase"])==(m["turn"],m["phase"])]
        assert [int(m["layer"]) for m in group]==list(range(40))
        assert all(int(m["misses"])==sum(int(m[k]) for k in ("first_cold","first_evicted","repeated")) for m in group)
        assert sum(int(m["slots"]) for m in group)==int(r["slots"])==8243
        assert sum(int(m["misses"]) for m in group)==int(r["misses"])
        assert sum(int(m["misses"])*int(m["expert_bytes"]) for m in group)==int(r["bytes"])
        if r["phase"]=="generation":
            assert all(int(m["rounds"])==int(reference[int(r["turn"])]["rounds"]) for m in group)
    work = read(B/"v60-known-work.csv")
    assert len(work)==15
    for turn,bulk in enumerate((600,744,744),1):
        cells = [r for r in work if int(r["turn"])==turn]
        assert [int(r["window"]) for r in cells]==[8,16,32,64,128]
        assert len(set(r["raw_bytes"] for r in cells))==1
        for r in cells:
            w = int(r["window"])
            assert int(r["positions"])==bulk and int(r["groups"])==(bulk+w-1)//w
            assert 0<int(r["unique_bytes"])<=int(r["quad_bytes"])<=int(r["raw_bytes"])
        for a,b in zip(cells,cells[1:]):
            assert all(int(b[k])<=int(a[k]) for k in ("quad_bytes","unique_bytes"))
    for w in (8,16,32,64,128):
        print("known width, logical TB raw, groups of four, unique",w,
              *(round(sum(int(r[k]) for r in work if int(r["window"])==w)/1e12,4)
                for k in ("raw_bytes","quad_bytes","unique_bytes")))
    costs = read(B/"v60-costs.csv")
    buckets = [r for r in read(B/"v60-rounds.csv") if r["label"]==SOURCE]
    assert sum(int(r["rounds"]) for r in costs)==2358
    for r in buckets:
        cells = [x for x in costs if x["turn"]==r["run"] and x["width"]==r["width"]]
        assert sum(int(x["rounds"]) for x in cells)==int(r["rounds"])
    for i in range(4):
        group = [r for r in costs if int(r["turn"])==i]
        q, = [x for x in current if x["phase"]=="generation" and int(x["turn"])==i]
        assert sum(int(r["payload"]) for r in group)==int(q["bytes"])
        assert sum(int(r["misses"]) for r in group)==int(q["misses"])
    for r in costs:
        n,m = int(r["rounds"]),int(r["misses"])
        assert n>0 and 0<=int(r["gate_overlap_ns"])<=int(r["copy_ns"])
        assert 0<int(r["busy_ns"])<=int(r["target_ns"])
        assert {"0":m==0,"1-4":n<=m<=4*n,"5+":m>=5*n}[r["miss_bucket"]]
    print("generation copy, gate overlap, fill s",
          *(round(sum(int(r[k]) for r in costs)/1e9,4) for k in ("copy_ns","gate_overlap_ns","fill_ns")))
    for w in (1,2,3,4,6,8):
        cells = [r for r in costs if int(r["width"])==w]
        print("width, rounds, misses, payload GB, copy ms",w,
              *(sum(int(r[k]) for r in cells) for k in ("rounds","misses")),
              round(sum(int(r["payload"]) for r in cells)/1e9,5),round(sum(int(r["copy_ns"]) for r in cells)/1e6,2))
    print("cold first, evicted first, repeat",*(sum(int(r[k]) for r in misses)
                                               for k in ("first_cold","first_evicted","repeated")))
    print("policy, misses, input GB, generation GB, total GB")
    for name in dict.fromkeys(r["policy"] for r in policies):
        cells = [r for r in policies if r["policy"]==name]
        assert [(r["turn"],r["phase"]) for r in cells]==entries
        assert all(int(r["unused"])>=0 and int(r["bytes"])>=0 for r in cells)
        gb = [sum(int(r["bytes"]) for r in group)/1e9 for group in (cells[::2],cells[1::2],cells)]
        print(name,sum(int(r["misses"]) for r in cells),*(round(v,5) for v in gb))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["child"]:
        assert digest(EXE.read_bytes())==BINARY
        subprocess.run([EXE,*options()],input=b"next\n"*3,check=True)
    elif sys.argv[1:]==["capture"]:
        capture()
    elif sys.argv[1:]==["export"]:
        export()
        check()
    elif not sys.argv[1:]:
        check()
    else:
        raise SystemExit("pass capture or export for private local data")
