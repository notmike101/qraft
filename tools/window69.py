"""Check Q4_K / Q5_K gate timings, down boundaries and matching SM86 profiles."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys

from opening58 import B, digest, read
from window64 import LAYERS
from zip60 import COUNTERS
from session69 import save

SEEDS = (69,70)
HASHES = {
    "warp":"de56caf14b6c438c67ecb19dcfa9637ce3278b0fa8c75bd9ad1ab444e7a4cfd4",
    "group":"4217a40449d1e7c9d78484df239a6c26ba507de6ceb4e42c6602645f8cb74df3",
    "down":"1b8bc43c308434c872cf1460f54e0edd87e310735f23f983023cec24bbd56da2",
}


def fingerprint(base,kind):
    item = json.loads(base.with_suffix(".hash").read_bytes())
    assert digest(Path(item["Path"]).read_bytes())==HASHES[kind]==item["Hash"].lower()


def source(kind,seed):
    base = Path(f"results/v69-{kind}-{seed}")
    fingerprint(base,kind)
    assert not base.with_suffix(".err").read_bytes().strip()
    yield from read(base.with_suffix(".csv"))


def summaries(kind,table,seeds=SEEDS):
    warp = kind=="warp"
    count = {'warp':10,'joint':7,'group':2}[kind]
    starts = (0,68864,132352,176128,191744 if warp else 191232)
    exact = (512 if warp else 1024)*8*512*2
    rows = iter(table)
    samples = defaultdict(list)
    for seed in seeds:
        for layer in LAYERS:
            bits = 4 if layer<24 else 5
            for start in starts:
                for p in range(12):
                    reverse = (p+seed)%2
                    order = list(range(count))
                    if reverse:
                        order.reverse()
                    for index in order:
                        arm = (index+(p+1)//2+seed)%count if count>2 else index
                        r = next(rows)
                        assert [int(r[k]) for k in ("seed","layer","bits","start","pass","arm","exact")]==[
                            seed,layer,bits,start,p,arm,exact]
                        assert 0<float(r["us"])<1e6
                        samples[bits,seed,layer,start,reverse,arm].append(float(r["us"]))
    assert next(rows,None) is None
    for bits in (4,5):
        for arm in range(1,count):
            paired = []
            for key,values in samples.items():
                if key[0]==bits and key[-1]==arm:
                    control = samples[(*key[:-1],0)]
                    assert len(control)==len(values)==6
                    paired.append((median(control),median(values)))
            assert len(paired)==40*len(seeds)
            diffs = [(b/a-1)*100 for a,b in paired]
            yield dict(probe=kind,bits=bits,arm=arm,pairs=len(paired),wins=sum(v<0 for v in diffs),
                       control_us=round(median(a for a,b in paired),4),
                       test_us=round(median(b for a,b in paired),4),
                       median_change_pct=round(median(diffs),3),
                       min_change_pct=round(min(diffs),3),max_change_pct=round(max(diffs),3))


def counters():
    # The first group captures stopped after two 512-wide controls.
    # Retain them with separate labels, outside the complete comparison.
    for tag in ("warp","group","complete"):
        for bits in (4,5):
            warp = tag=="warp"
            arm = 7 if warp else 1
            base = Path(f"profiles/v69-{tag}-{bits}-{arm}")
            fingerprint(base,"warp" if warp else "group")
            assert json.loads(base.with_suffix(".args").read_bytes())==["69",str(bits),str(arm)]
            units,*rows = read(Path(str(base)+"-raw.csv"))
            assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in rows})==1
            it = iter(rows)
            tiles = ["routedTile","routedTile","matrixExpert" if bits==4 else "routedTile"]
            names = ["distribute","scheduleTails"]+["stageGate"]*(1 if bits==4 else 2)+tiles*2
            for group,width in enumerate((512,512,1024) if tag=="complete" else (512,512)):
                for i,name in enumerate(names):
                    r = next(it)
                    assert name in r["Kernel Name"] and r["CC"]=="8.6"
                    yield dict(probe=tag,bits=bits,group=group,width=width,index=i,kernel=name,
                               grid=r["Grid Size"],block=r["Block Size"],
                               **{k:r[v].replace(",","") for k,v in COUNTERS.items()})
            assert next(it,None) is None


def capture():
    for kind in ("warp","group"):
        save(kind,[r for seed in SEEDS for r in source(kind,seed)])
    save("down",list(source("down",69)))
    save("compute",list(counters()))
    save("summary",[r for k in ("warp","group") for r in summaries(k,read(B/f"v69-{k}.csv"))])
    for path in ("gate4","gate5","down"):
        log = Path(f"results/v69-mem-{path}.log").read_text(encoding="utf-8-sig")
        assert "ERROR SUMMARY: 0 errors" in log


def check():
    summary = read(B/"v69-summary.csv")
    expected = [r for k in ("warp","group") for r in summaries(k,read(B/f"v69-{k}.csv"))]
    assert summary==[{k:str(v) for k,v in r.items()} for r in expected]
    for r in summary:
        print(*(r[key] for key in ("probe","bits","arm","wins","control_us","test_us","median_change_pct",
                                   "min_change_pct","max_change_pct")))
    down = read(B/"v69-down.csv")
    assert len(down)==18
    for layer,bits in ((0,5),(25,6)):
        part = [r for r in down if int(r["layer"])==layer]
        assert [int(r["start"]) for r in part]==[0,68864,132352,176128,191232,-1,-2,-3,-4]
        assert all(int(r["bits"])==bits and int(r["exact"])==1024*8*2048 for r in part)
        assert [(int(r["regular"]),int(r["tails"])) for r in part[-4:]]==[
            (1024,0),(1024,0),(992,256),(1120,0)]
    data = read(B/"v69-compute.csv")
    assert len(data)==133
    for tag in ("warp","group","complete"):
        for bits in (4,5):
            rows = [r for r in data if r["probe"]==tag and int(r["bits"])==bits]
            per = 9 if bits==4 else 10
            assert len(rows)==per*(3 if tag=="complete" else 2)
            for i,r in enumerate(rows):
                assert int(r["group"])==i//per and int(r["index"])==i%per
                assert int(r["width"])==(512 if i<2*per else 1024)
                assert int(r["elapsed_ns"])>0 and int(r["inst"])>0
            if tag=="group":
                continue
            for arm,part in enumerate((rows[:-per],rows[-per:])):
                if tag=="warp":
                    single = 4 if bits==4 else 5
                    part = [part[single],part[single+3]]
                print(tag,bits,arm,*(sum(int(r[k]) for r in part) for k in
                                       ("dram_read","inst","local_ld","elapsed_ns")))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        capture()
    else:
        assert len(sys.argv)==1
    check()
