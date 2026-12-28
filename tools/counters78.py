"""Check Nsight Compute samples from the two selected Q8 reductions."""
import json
from pathlib import Path
import sys

from fold77 import BINARY, SHAPES
from opening58 import B, digest, read
from session78 import save
from zip60 import COUNTERS

TESTS = ((4,"blk.0.hc_attn_up.weight",3),(6,"blk.0.ffn_down_shexp.weight",2))
METRICS = dict(COUNTERS,wait_pct="smsp__warp_issue_stalled_wait_per_warp_active.pct",
               short_scoreboard_pct="smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
               issue_pct="smsp__issue_active.avg.pct_of_peak_sustained_active")


def samples():
    for i,key,bits in TESTS:
        base = Path(f"profiles/v77-fold-{i}-{bits}")
        sha = json.loads(base.with_suffix(".hash").read_bytes())
        assert digest(Path(sha["Path"]).read_bytes())==sha["Hash"].lower()==BINARY
        assert json.loads(base.with_suffix(".args").read_bytes())==["77",key,str(bits)]
        units,*rows = read(Path(str(base)+"-raw.csv"))
        assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in rows})==1
        for j,(name,r) in enumerate(zip(("zipPositions","zippedPrompt","pack","projection"),rows,strict=True)):
            assert name in r["Kernel Name"] and r["CC"]=="8.6"
            yield dict(key=key,bits=bits if j>=2 else 0,kernel=name,grid=r["Grid Size"],block=r["Block Size"],
                       **{k:r[v].replace(",","") for k,v in METRICS.items()})


def check():
    data = iter(read(B/"v78-compute.csv"))
    for _,key,bits in TESTS:
        n,m = SHAPES[key]
        for arm in (0,bits):
            names = ("pack","projection") if arm else ("zipPositions","zippedPrompt")
            for name,grid,block in ((names[0],(n//256,64,1),256),(names[1],(4,16,m//64),128)):
                r = next(data)
                assert r["key"]==key and r["kernel"]==name and int(r["bits"])==arm
                assert r["grid"]==str(grid) and r["block"]==str((block,1,1))
                assert int(r["elapsed_ns"])>0 and all(float(r[k])>=0 for k in METRICS)
                print(key,name,r["inst"],r["registers"],r["local_ld"])
    assert next(data,None) is None


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("compute",list(samples()))
    else:
        assert len(sys.argv)==1
    check()
