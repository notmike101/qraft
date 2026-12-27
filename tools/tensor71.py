"""Stock-driver evidence for the tensor throughput question, without a device modification."""
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys

from basalt70 import functions
from fusion71 import save
from opening58 import B, digest, read
from session71 import BASE, BINARY, NATIVE
from zip60 import COUNTERS

PROBE = "7d81e4b6c2f2c621ae1646aee2e5c3c1624a7f03daa40590c39c39bfdfbad8d7"
# Output rows, K, positions, threads, matrix launches per live draft, arm.
SHAPES = ((6144,2048,8,128,10,11),(2048,6144,8,512,5,10),
          (2048,2048,8,256,10,12),(512,2048,8,512,10,10),(26624,2048,7,64,1,3))
CLASSES = ("draftTile","windowDots","windowValues")
PHASES = ("prefill layer sweep","target verify","draft","draft restore","known input")


def timeline():
    # Count GPU work fully contained in an NVTX window. In particular, the
    # proposer replay after each answer is outside the real draft ranges.
    uri = BASE.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        spans = list(db.execute("""SELECT start,end,text FROM NVTX_EVENTS
            WHERE text IN (?,?,?,?,?) ORDER BY start""",PHASES))
        assert all(left[1]<=right[0] for left,right in zip(spans,spans[1:]))
        counts = Counter(s[2] for s in spans)
        assert [counts[k] for k in PHASES]==[4,2429,1919,1,3]
        starts = [a for a,_,_ in spans]
        keys = dict(db.execute("""SELECT id,value FROM StringIds
            WHERE value IN (?,?,?) OR value LIKE 'ampere_%'""",CLASSES))
        grouped = defaultdict(Counter)
        for a,b,i,x,threads in db.execute("""SELECT start,end,shortName,gridX,blockX
                FROM CUPTI_ACTIVITY_KIND_KERNEL"""):
            if i not in keys:
                continue
            name = keys[i]
            if name not in CLASSES:
                assert "gemm_bf16" in name
                name = "cuBLAS_BF16"
            j = bisect_right(starts,a)-1
            phase = spans[j][2] if j>=0 and b<=spans[j][1] else "outside"
            grouped[phase,name,x,threads].update(calls=1,ns=b-a)
        for phase in (*PHASES,"outside"):
            for name in (*CLASSES,"cuBLAS_BF16"):
                found = [(x,t,v) for (p,k,x,t),v in grouped.items() if p==phase and k==name]
                for x,t,c in sorted(found or [(0,0,Counter())]):
                    yield dict(phase=phase,ranges=counts[phase],kernel=name,x=x,threads=t,
                               calls=c["calls"],summed_ns=c["ns"])


def assembly():
    assert digest(NATIVE.read_bytes())==BINARY
    keys = {r["symbol"]:r["group"] for r in read(B/"v71-instructions.csv")}
    for name in functions(NATIVE):
        for kind in CLASSES:
            if kind in name:
                keys[name] = kind
    # Static instructions per symbol. These counts say nothing about loop
    # trip counts, execution frequency or utilization.
    text = subprocess.check_output(["cuobjdump","-sass","-fun",",".join(keys),NATIVE],text=True)
    for section in text.split("Function : ")[1:]:
        name = section.split()[0]
        opcodes = re.findall(r"/\*[\da-fA-F]+\*/\s+(?:@!?P\d+\s+)?([A-Z][A-Z0-9_.]*)",section)
        assert opcodes
        tensor = [op for op in opcodes if op.startswith(("HMMA","IMMA","BMMA","DMMA"))]
        yield dict(family=keys[name],symbol=name,ffma=sum(op.startswith("FFMA") for op in opcodes),
                   tensor=len(tensor),bf16=sum("BF16" in op for op in tensor),tf32=sum("TF32" in op for op in tensor))


def profile():
    base = Path("profiles/v71-tensor")
    meta = json.loads(base.with_suffix(".hash").read_bytes())
    assert digest(Path(meta["Path"]).read_bytes())==meta["Hash"].lower()==PROBE
    assert json.loads(base.with_suffix(".args").read_bytes())==["--engine-shapes"]
    log = base.with_suffix(".log").read_text(encoding="utf-8-sig")
    units,*rows = read(Path(str(base)+"-raw.csv"))
    assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in rows})==1
    for (m,k,b,t,_,arm),r in zip(SHAPES,rows,strict=True):
        assert f"{m},{k},{b},{arm},{m*b}" in log
        assert "draftTile" in r["Kernel Name"] and r["CC"]=="8.6"
        assert r["Grid Size"]==f"({m//16}, 1, 1)" and r["Block Size"]==f"({t}, 1, 1)"
        metrics = dict(COUNTERS,tensor_pct="sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed")
        yield dict(m=m,k=k,b=b,threads=t,exact=m*b,weight_bytes=2*m*k,
                   **{key:r[field].replace(",","") for key,field in metrics.items()})


def check():
    symbols = read(B/"v71-math.csv")
    assert len(symbols)==len({r["symbol"] for r in symbols})
    linked = {r["symbol"] for r in symbols if r["family"] in ("control","fusion")}
    assert linked=={r["symbol"] for r in read(B/"v71-instructions.csv")}
    for r in symbols:
        count = int(r["tensor"])
        if r["family"]=="draftTile":
            assert count==int(r["bf16"])>0
        elif r["family"] in ("windowDots","windowValues"):
            assert count==int(r["tf32"])>0
        else:
            assert not count
    assert all(any(r["family"]==k for r in symbols) for k in CLASSES)
    data = read(B/"v71-tensor-time.csv")
    for phase in (*PHASES,"outside"):
        assert {r["kernel"] for r in data if r["phase"]==phase}=={*CLASSES,"cuBLAS_BF16"}
    assert not sum(int(r["calls"]) for r in data if r["phase"]=="prefill layer sweep")
    live = [r for r in data if r["phase"]=="draft"]
    for k in (*CLASSES,"cuBLAS_BF16"):
        part = [r for r in live if r["kernel"]==k]
        print(k,sum(int(r["calls"]) for r in part),sum(int(r["summed_ns"]) for r in part)/1e6)
    for (m,k,b,t,n,_),r in zip(SHAPES,read(B/"v71-tensor-compute.csv"),strict=True):
        assert [int(r[key]) for key in ("m","k","b","threads","exact","weight_bytes")]==[m,k,b,t,m*b,m*k*2]
        group, = [a for a in live if a["kernel"]=="draftTile" and int(a["x"])==m//16 and int(a["threads"])==t]
        assert int(group["calls"])==1919*n
        assert 0<float(r["tensor_pct"])<=100 and 0<float(r["dram_pct"])<=100
        print(m,k,b,r["dram_pct"],r["tensor_pct"])
    assert sum(int(r["calls"]) for r in data if r["kernel"]=="draftTile" and r["phase"]=="outside")==4516*36


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("tensor-time",list(timeline()))
        save("math",list(assembly()))
        save("tensor-compute",list(profile()))
    else:
        assert len(sys.argv)==1
    check()
