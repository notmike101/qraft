"""Verify coverage and paired event timings for the 260-output injection probe."""
import csv
import json
from pathlib import Path
from statistics import median
import sys

from counters78 import METRICS
from opening58 import B, digest, read

BINARY = "c70eac58b48c633b6fab9419e522b0763cccfa1e52fb275f108fa391f2911047"
SEEDS = range(79,83)
OUTPUT = B/"v79-tail.csv"


def coverage(tiles,arm):
    for i in range(4*((65*tiles+3)//4)):
        block,warp = divmod(i,4)
        if arm==1:
            g,t = divmod(block,tiles)
            group,tile = (4*g+warp,t) if g<16 else (64,4*t+warp)
        elif arm==2:
            group,tile = divmod(i,tiles)
        else:
            tile,group = divmod(i,65)
        if group<65 and tile<tiles:
            yield group,tile


def check(data):
    it = iter(data)
    pairs = {}
    for seed in SEEDS:
        for batch in (256,240):
            for p in range(20):
                reverse = (seed+p)%2
                times = {}
                for j in range(4):
                    arm = 3-j if reverse else j
                    r = next(it)
                    assert r["key"]=="blk.0.hc_attn_down_inject.weight"
                    assert [int(r[k]) for k in ("n","m","batch","seed","pass","arm","exact")]==[
                        8192,260,batch,seed,p,arm,batch*260]
                    times[arm] = float(r["us"])
                    assert 0<times[arm]<1e6
                for arm in (1,2,3):
                    pairs.setdefault((batch,arm),[]).append((seed,reverse,100*(times[arm]/times[0]-1)))
    assert next(it,None) is None
    for (batch,arm),rows in pairs.items():
        tiles = batch//8
        assert sorted(coverage(tiles,arm))==[(g,t) for g in range(65) for t in range(tiles)]
        def mid(col,value):
            return round(median(r[2] for r in rows if r[col]==value),3)
        print(batch,arm,"median %",round(median(r[2] for r in rows),3),
              "wins",sum(r[2]<0 for r in rows),"by order",[mid(1,i) for i in (0,1)],
              "by seed",[mid(0,s) for s in SEEDS])


def counters():
    for arm in (1,2,3):
        base = Path(f"profiles/v79-inject-{arm}")
        meta = json.loads(base.with_suffix(".hash").read_bytes())
        assert digest(Path(meta["Path"]).read_bytes())==meta["Hash"].lower()==BINARY
        assert json.loads(base.with_suffix(".args").read_bytes())==[
            "79","blk.0.hc_attn_down_inject.weight",str(arm)]
        units,*rows = read(Path(str(base)+"-raw.csv"))
        assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in rows})==1
        for j,(name,r) in enumerate(zip(("zipPositions","zippedPrompt","zipPositions","inject"),rows,strict=True)):
            assert name in r["Kernel Name"] and r["CC"]=="8.6"
            yield dict(pair=arm,arm=arm if j>=2 else 0,kernel=name,grid=r["Grid Size"],block=r["Block Size"],
                       **{k:r[v].replace(",","") for k,v in METRICS.items()})


def check_counters():
    data = iter(read(B/"v79-compute.csv"))
    for pair in (1,2,3):
        for arm in (0,pair):
            for name,grid,block in (("zipPositions",(32,64,1),256),
                                    ("inject" if arm else "zippedPrompt",(520,1,1) if arm else (1,32,17),128)):
                r = next(data)
                assert (int(r["pair"]),int(r["arm"]),r["kernel"])==(pair,arm,name)
                assert r["grid"]==str(grid) and r["block"]==str((block,1,1))
                assert int(r["elapsed_ns"])>0 and all(float(r[k])>=0 for k in METRICS)
    assert next(data,None) is None


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        assert digest(Path("build/tail79/prompt_tail.exe").read_bytes())==BINARY
        data = []
        for seed in SEEDS:
            base = Path(f"results/v79-tail-{seed}")
            assert not base.with_suffix(".err").read_bytes().strip()
            data.extend(read(base.with_suffix(".csv")))
        check(data)
        samples = list(counters())
        with (B/"v79-compute.csv").open("w",encoding="utf-8",newline="") as out:
            writer = csv.DictWriter(out,list(samples[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(samples)
        with OUTPUT.open("w",encoding="utf-8",newline="") as out:
            writer = csv.DictWriter(out,list(data[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    else:
        assert len(sys.argv)==1
        check(read(OUTPUT))
    check_counters()
