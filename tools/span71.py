"""Time Q8 reuse across more positions, including every partial block."""
import json
from pathlib import Path
import sys
from basalt70 import word_stats, WEIGHTS
from fusion71 import save
from opening58 import B, digest, read
from zip60 import COUNTERS

BINARY = "cae2f36a15410b1b4b8ec2094f1257e3080c07def5b93d69195ed81301bb6264"
PROFILE = 4


def fingerprint(base):
    meta = json.loads(base.with_suffix(".hash").read_bytes())
    assert digest(Path(meta["Path"]).read_bytes())==meta["Hash"].lower()==BINARY


def records():
    # Same cases and seed grid as the v70 two-word experiment.
    for seed in range(70,74):
        base = Path(f"results/v71-span-{seed}")
        fingerprint(base)
        assert not base.with_suffix(".err").read_bytes().strip()
        yield from read(base.with_suffix(".csv"))


def kernels():
    base = Path(f"profiles/v71-span-4-{PROFILE}")
    fingerprint(base)
    assert json.loads(base.with_suffix(".args").read_bytes())==["71",WEIGHTS,str(PROFILE)]
    units,*rows = read(Path(str(base)+"-raw.csv"))
    assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in rows})==1
    expected = ["zipPositions","zippedPrompt"]*2
    if PROFILE in (4,5,6,9):
        expected.append("zippedPrompt")
    for i,(name,r) in enumerate(zip(expected,rows,strict=True)):
        assert name in r["Kernel Name"] and r["CC"]=="8.6"
        yield dict(arm=0 if i<2 else PROFILE,index=i,kernel=name,grid=r["Grid Size"],block=r["Block Size"],
                   **{k:r[v].replace(",","") for k,v in COUNTERS.items()})


def export():
    rows = list(records())
    save("span",rows)
    save("span-summary",list(word_stats(rows)))
    save("span-compute",list(kernels()))
    log = Path("results/v71-mem-span.log").read_text(encoding="utf-8-sig")
    assert "ERROR SUMMARY: 0 errors" in log


def check():
    summary = list(word_stats(read(B/"v71-span.csv")))
    assert [{k:str(v) for k,v in r.items()} for r in summary]==read(B/"v71-span-summary.csv")
    for arm in range(1,10):
        print(arm,[(r["wins"],r["median_change_pct"]) for r in summary if r["arm"]==arm and r["batch"]==256])
    rows = read(B/"v71-span-compute.csv")
    assert len(rows)==4+int(PROFILE in (4,5,6,9))
    for i,row in enumerate(rows):
        assert int(row["index"])==i and int(row["arm"])==(0 if i<2 else PROFILE)
        assert row["kernel"]==("zipPositions" if i in (0,2) else "zippedPrompt")
        assert int(row["elapsed_ns"])>0 and all(float(row[k])>=0 for k in COUNTERS)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        export()
    else:
        assert len(sys.argv)==1
    check()
