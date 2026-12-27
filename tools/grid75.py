"""Compare Q8 launch geometry while retaining the same reduction and packed input."""
import csv
import json
from pathlib import Path
import sys

from basalt70 import SHAPES, word_stats
from opening58 import B, digest, read
from zip60 import COUNTERS

BINARY = "fb394c8aa07ec77cea3d784b4769e38026f6cc546637c98575f4956ea96b0683"
# Only the last two variants change the number of warps per block.
STRIPES = (4,1,2,8,16,32,64,128,8,2)
THREADS = (128,)*8+(64,256)
PROFILE = 2


def save(name,rows):
    with (B/f"v75-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fingerprint(base):
    meta = json.loads(base.with_suffix(".hash").read_bytes())
    assert digest(Path(meta["Path"]).read_bytes())==meta["Hash"].lower()==BINARY


def measurements():
    for seed in range(70,74):
        base = Path(f"results/v75-grid-{seed}")
        fingerprint(base)
        assert not base.with_suffix(".err").read_bytes().strip()
        yield from read(base.with_suffix(".csv"))


def summary(raw):
    for row in word_stats(raw):
        arm = row["arm"]
        yield dict(**row,stripe=STRIPES[arm],threads=THREADS[arm])


def counters():
    for i,(key,(label,n,m)) in enumerate(SHAPES.items()):
        base = Path(f"profiles/v75-grid-{i}-{PROFILE}")
        fingerprint(base)
        assert json.loads(base.with_suffix(".args").read_bytes())==["71",key,str(PROFILE)]
        units,*rows = read(Path(str(base)+"-raw.csv"))
        assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in rows})==1
        for j,(name,row) in enumerate(zip(("zipPositions","zippedPrompt")*2,rows,strict=True)):
            assert name in row["Kernel Name"] and row["CC"]=="8.6"
            yield dict(projection=label,n=n,m=m,arm=PROFILE if j>=2 else 0,kernel=name,
                       grid=row["Grid Size"],block=row["Block Size"],
                       **{k:row[v].replace(",","") for k,v in COUNTERS.items()})


def check():
    raw = read(B/"v75-grid.csv")
    stats = list(summary(raw))
    assert [{k:str(v) for k,v in r.items()} for r in stats]==read(B/"v75-summary.csv")
    for arm in range(1,len(STRIPES)):
        print(arm,STRIPES[arm],THREADS[arm],[(r["wins"],r["median_change_pct"])
              for r in stats if r["arm"]==arm and r["batch"]==256])
    rows = iter(read(B/"v75-compute.csv"))
    for label,n,m in SHAPES.values():
        for arm in (0,PROFILE):
            threads,stripe = THREADS[arm],STRIPES[arm]
            for name,grid,t in (("zipPositions",f"({n//256}, 64, 1)",256),
                                ("zippedPrompt",f"({stripe}, 16, {m//(threads//8*stripe)})",threads)):
                row = next(rows)
                assert row["projection"]==label and row["kernel"]==name and int(row["arm"])==arm
                assert row["grid"]==grid and row["block"]==f"({t}, 1, 1)"
                assert int(row["elapsed_ns"])>0 and all(float(row[k])>=0 for k in COUNTERS)
    assert next(rows,None) is None


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        raw = list(measurements())
        save("grid",raw)
        save("summary",list(summary(raw)))
        save("compute",list(counters()))
    else:
        assert len(sys.argv)==1
    check()
