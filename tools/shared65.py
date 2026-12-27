"""Compare shared-memory activation staging and expanded scales on the large Q8 products."""
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from statistics import median
import sys

from opening58 import B, digest, read
from session63 import products
from session65 import save
from zip60 import COUNTERS, SHAPES

BINARY = "57002b4578bb21c628da61d629e909c67921313c19bbf59f7e3f3b813bcf5a10"
SEEDS = range(65,69)
SCALES = (2,3,8,12)
COUNTS = dict(COUNTERS,bank_conflicts="l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
              barrier_pct="smsp__warp_issue_stalled_barrier_per_warp_active.pct")
PROBES = [("blk.0.attn_qkv_gate.weight",2),("blk.0.attn_qkv_gate.weight",7)]


def verify(base,binary=BINARY):
    meta = json.loads(base.with_suffix(".hash").read_bytes())
    assert digest(Path(meta["Path"]).read_bytes())==binary==meta["Hash"].lower()


def samples():
    for seed in SEEDS:
        base = Path(f"results/v65-shared-{seed}")
        verify(base)
        assert not base.with_suffix(".err").read_bytes()
        rows = read(base.with_suffix(".csv"))
        assert all(int(r["seed"])==seed for r in rows)
        yield from rows


def plan(arm):
    return ["zipPositions","zippedPrompt","zipPositions"]+(["expandScales"] if arm in SCALES else [])+["sharedInput"]


def product_rows():
    for version in (64,65):
        path = Path(f"profiles/v{version}-session.sqlite")
        uri = path.resolve().as_uri()+"?mode=ro"
        with closing(sqlite3.connect(uri,uri=True)) as db:
            yield from products(db,version)


def check_products():
    data = read(B/"v65-products.csv")
    for version in (64,65):
        by_name = Counter()
        spans = read(B/f"v{version}-sweeps.csv")
        shapes = read(B/f"v{version}-shapes.csv")
        for i,span in enumerate(spans):
            chunks = int(span["chunks"])
            shared = 40*chunks - (38*(chunks//2) if version==65 else 0)
            count = Counter()
            observed = Counter()
            for r in data:
                if int(r["version"])==version and int(r["sweep"])==i:
                    count[r["role"]] += int(r["calls"])
                    by_name[r["role"]] += int(r["elapsed_ns"])
                    observed[r["kernel"]] += int(r["elapsed_ns"])
            assert count=={"gdn":30*chunks, "qsa":10*chunks, "out":40*chunks, "kv":20*chunks,
                           "res-down":80*chunks, "res-up":80*chunks, "shared-down":shared,
                           "shared-up":2*shared, "stage":240*chunks+2*shared},count
            recorded = Counter()
            for r in shapes:
                if r["start_token"]==span["start_token"] and r["kernel"] in observed:
                    recorded[r["kernel"]] += int(r["elapsed_ns"])
            assert recorded==observed
        print(version,"projection s",{k:round(t/1e9,4) for k,t in by_name.items()})
        print("three largest s",round(sum(by_name[k] for k in ("gdn","qsa","out"))/1e9,4))


def metrics():
    for key,arm in PROBES:
        tag = SHAPES[key][0]
        base = Path(f"profiles/v65-shared-{tag}-{arm}")
        verify(base)
        assert json.loads(base.with_suffix(".args").read_bytes())==["65",key,str(arm)]
        units,*rows = read(Path(str(base)+"-raw.csv"))
        assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in rows})==1
        for index,(name,r) in enumerate(zip(plan(arm),rows,strict=True)):
            assert name in r["Kernel Name"] and r["CC"]=="8.6"
            yield dict(key=key,arm=arm,index=index,kernel=name,grid=r["Grid Size"],block=r["Block Size"],
                       **{k:r[v].replace(",","") for k,v in COUNTS.items()})


def summaries(rows):
    it = iter(rows)
    times = defaultdict(list)
    for seed in SEEDS:
        for b in (256,240):
            for key,(_,n,m) in SHAPES.items():
                for p in range(8):
                    reverse = (seed+p)%2
                    for j in range(15):
                        a = 14-j if reverse else j
                        r = next(it)
                        assert r["key"]==key
                        assert [int(r[k]) for k in ("seed","batch","n","m","pass","arm","exact")]==[
                            seed,b,n,m,p,a,b*m]
                        assert 0<float(r["us"])<1e5
                        times[key,b,a,seed,reverse].append(float(r["us"]))
    assert next(it,None) is None
    for key in SHAPES:
        for b in (256,240):
            for a in range(1,15):
                old,new = [[median(times[key,b,i,s,o]) for s in SEEDS for o in (0,1)] for i in (0,a)]
                gains = [100*(1-y/x) for x,y in zip(old,new)]
                yield dict(key=key,batch=b,arm=a,baseline_us=round(median(old),5),test_us=round(median(new),5),
                           median_gain=round(median(gains),5),min_gain=round(min(gains),5),
                           max_gain=round(max(gains),5),wins=sum(g>0 for g in gains),pairs=len(gains))


def check():
    check_products()
    data = list(summaries(read(B/"v65-shared.csv")))
    assert [{k:str(v) for k,v in r.items()} for r in data]==read(B/"v65-shared-summary.csv")
    for key in SHAPES:
        for b in (256,240):
            rows = [r for r in data if r["key"]==key and r["batch"]==b]
            print(key,b,"median % by arm",*[round(r["median_gain"],2) for r in rows])
            print("best",max(rows,key=lambda r:r["median_gain"]))
    it = iter(read(B/"v65-shared-compute.csv"))
    for key,arm in PROBES:
        for i,name in enumerate(plan(arm)):
            r = next(it)
            assert (r["key"],int(r["arm"]),int(r["index"]),r["kernel"])==(key,arm,i,name)
            assert all(0<=float(r[k]) for k in COUNTS)
            if name in ("zippedPrompt","sharedInput"):
                print(key,arm,name,*(r[k] for k in ("inst","global_ld","l2_read","bank_conflicts","barrier_pct","local_ld","registers","occupancy_pct")))
    assert next(it,None) is None


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["products"]:
        save("products",list(product_rows()))
        check_products()
        sys.exit()
    if sys.argv[1:] in (["timings"],["export"]):
        save("shared",list(samples()))
        save("shared-summary",list(summaries(read(B/"v65-shared.csv"))))
        if sys.argv[1:]==["timings"]:
            for row in read(B/"v65-shared-summary.csv"):
                if int(row["wins"])>=6:
                    print(row)
            sys.exit(0)
        save("shared-compute",list(metrics()))
    else:
        assert len(sys.argv)==1
    check()
