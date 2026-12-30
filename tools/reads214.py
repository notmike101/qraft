"""Measure same-layer reuse distances in two full Nsight Systems verification traces."""
from collections import defaultdict
from contextlib import closing
from statistics import median
import sqlite3
import sys

from opening58 import B,read
from tiles94 import save

ROWS = {"gdn":12352,"qsa":9216}
SIZE = {k:m*(2048+64*2) for k,m in ROWS.items()}
PASS = 30*SIZE["gdn"]+10*SIZE["qsa"]
SHAPE = {(1,"gdn"):("narrowInput",1544,128),(1,"qsa"):("subwarpInput",576,128),
         (2,"gdn"):("jointPanel",1544,128),(2,"qsa"):("jointPanel",2304,64)}


def family(layer):
    return "qsa" if layer%4==3 else "gdn"


def pairs(targets):
    for i,(a,b) in enumerate(zip(targets,targets[1:])):
        if a["turn"]==b["turn"] and int(a["width"])<=2 and int(b["width"])<=2:
            yield i,int(a["width"]),int(b["width"])


def trace(db,targets):
    ranges = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='target verify' ORDER BY start"))
    assert len(ranges)==len(targets)==2429
    panels = [[] for _ in ranges]
    rows = db.execute("""SELECT k.start,k.end,k.gridX,k.blockX,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.shortName=s.id WHERE k.start>=? AND
        s.value IN ('narrowInput','jointPanel','subwarpInput') ORDER BY k.start""",(ranges[0][0],))
    i = 0
    for begin,end,x,threads,name in rows:
        while i<len(ranges) and ranges[i][1]<=begin:
            i += 1
        if i==len(ranges):
            break
        if begin<ranges[i][0]:
            continue  # Tool feedback, outside target verification.
        width = int(targets[i]["width"])
        if width>2:
            continue
        assert ranges[i][0]<=begin<end<=ranges[i][1]
        block = panels[i]
        assert not block or block[-1][1]<=begin
        assert (name,x,threads)==SHAPE[width,family(len(block))]
        block.append((begin,end))
    for i,r in enumerate(targets):
        assert int(r["step"])==i and int(r["target_ns"])==ranges[i][1]-ranges[i][0]
        if int(r["width"])<=2:
            assert len(panels[i])==40
            assert sum(end-begin for begin,end in panels[i])==int(r["input_ns"])
    return panels


def measure(v):
    targets = read(B/f"v{v}-targets.csv")
    with closing(sqlite3.connect(f"file:profiles/v{v}-session.sqlite?mode=ro",uri=True)) as db:
        panels = trace(db,targets)
    gaps = defaultdict(list)
    for i,a,b in pairs(targets):
        for layer,((_,end),(begin,_)) in enumerate(zip(panels[i],panels[i+1],strict=True)):
            assert begin>end
            gaps[targets[i]["turn"],a,b,family(layer)].append(begin-end)
    for (turn,a,b,key),xs in sorted(gaps.items()):
        yield dict(version=v,turn=turn,prior=a,current=b,family=key,visits=len(xs),min_ns=min(xs),
                   median_ns=median(xs),max_ns=max(xs),other_input_weights=PASS-SIZE[key])


def budget(v):
    counters = read(B/"v158-compute.csv")
    costs = read(B/f"v{v}-verification.csv")
    targets = read(B/f"v{v}-targets.csv")
    for width,rounds in ((1,944),(2,889)):
        subset = [r for r in targets if int(r["width"])==width]
        assert len(subset)==rounds
        measured = [r for r in costs if int(r["width"])==width]
        assert sum(int(r["exclusive_ns"]) for r in measured)==sum(int(r["busy_ns"]) for r in subset)
        for name in sorted({SHAPE[width,k][0] for k in ROWS}):
            entry, = [r for r in measured if r["kernel"]==name]
            keys = [k for k in ROWS if SHAPE[width,k][0]==name]
            calls = logical = dram = sectors = 0
            for key in keys:
                samples = [r for r in counters if int(r["width"])==width and family(int(r["layer"]))==key]
                assert len(samples)==3 and all(r["kernel"].startswith(name+"<") for r in samples)
                layers = 30 if key=="gdn" else 10
                calls += layers
                logical += layers*SIZE[key]
                dram += layers*median(int(r["dram_read"]) for r in samples)
                sectors += layers*median(int(r["global_ld"]) for r in samples)
            assert int(entry["calls"])==rounds*calls
            yield dict(version=v,width=width,kernel=name,rounds=rounds,calls=rounds*calls,
                       weight_bytes_per_round=logical,replay_global_request_bytes_per_round=32*sectors,
                       replay_dram_read_bytes_per_round=dram,kernel_ns=int(entry["kernel_ns"]),
                       exclusive_ns=int(entry["exclusive_ns"]))


def check():
    draws = [next(r for r in read(B/f"v{v}-checks.csv") if r["item"]=="draws") for v in (147,209)]
    assert draws[0]==draws[1]
    rows = read(B/"v214-reuse.csv")
    assert len(rows)==64
    for v in (147,209):
        selected = [r for r in rows if int(r["version"])==v]
        counts = defaultdict(int)
        assert len({(r["turn"],r["prior"],r["current"],r["family"]) for r in selected})==32
        for i,a,b in pairs(read(B/f"v{v}-targets.csv")):
            counts[a,b] += 1
        assert counts=={(1,1):399,(1,2):363,(2,1):355,(2,2):334}
        for key in ROWS:
            values = [r for r in selected if r["family"]==key]
            assert len(values)==16
            assert all(int(r["other_input_weights"])==PASS-SIZE[key] and
                       0<int(r["min_ns"])<=float(r["median_ns"])<=int(r["max_ns"]) for r in values)
            for (a,b),n in counts.items():
                assert sum(int(r["visits"]) for r in values if (int(r["prior"]),int(r["current"]))==(a,b))==n*(30 if key=="gdn" else 10)
        print(v,dict(counts),min(int(r["min_ns"]) for r in selected)/1e6,"ms minimum")
    budget_rows = list(budget(147))+list(budget(209))
    assert [{k:str(v) for k,v in row.items()} for row in budget_rows]==read(B/"v214-reads.csv")
    for r in budget_rows:
        print(r["version"],r["width"],r["kernel"],r["weight_bytes_per_round"],
              r["replay_dram_read_bytes_per_round"],r["exclusive_ns"]/1e9)


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Optional export requires both traces.")
    if sys.argv[1:]:
        save(214,"reuse",list(measure(147))+list(measure(209)))
        save(214,"reads",list(budget(147))+list(budget(209)))
    check()
