"""Separate the all-prepared advantage from the cost of an in-window Q6_K cache."""
from collections import Counter
from pathlib import Path
from statistics import median
import sys

from opening58 import B, read
from reuse82 import visits
from six172 import PLANE, spare
from strip151 import LAYERS, STARTS
from strip173 import route, SEEDS
from tiles94 import save


def counts():
    route()
    raw = Path("results/v64-route.bin").read_bytes()
    for layer in LAYERS:
        for start in STARTS:
            if start<0:
                continue
            for window in range(3):
                first = (layer*192574+start+window*2048)*8
                ids = raw[first:first+2048*8]
                assert len(ids)==2048*8 and all(len(set(ids[i:i+8]))==8 for i in range(0,len(ids),8))
                by_expert = Counter(ids)
                ranks = sorted((visits(by_expert[e])[0] for e in range(256)),reverse=True)
                yield dict(layer=layer,start=start,window=window,pairs=sum(ranks),
                           top4=sum(ranks[:4]),top15=sum(ranks[:15]))


def price(coverage):
    def series(v):
        return {(int(r["seed"]),int(r["layer"]),int(r["start"]),int(r["rows"])):r
                for r in read(B/f"v{v}-summary.csv") if r["first"]=="-1"}
    ideal,live = series(173),series(174)
    assert len(ideal)==len(live)==120 and set(ideal)==set(live)
    for (seed,layer,start,arm),r in live.items():
        ref = ideal[seed,layer,start,4]
        limit = 4 if arm==2 else 15
        windows = [x for x in coverage if (int(x["layer"]),int(x["start"]))==(layer,start)]
        assert len(windows)==3
        hits = sum(int(x[f"top{limit}"]) for x in windows)
        total = sum(int(x["pairs"]) for x in windows)
        def delta(row):
            return 1000*(float(row["test_ms"])-float(row["control_ms"]))
        # Sensitivity only. Equal time per tile ignores differences in cache
        # locality and in how much of each partially populated grid is live.
        yield dict(seed=seed,layer=layer,start=start,planes=limit,hits=hits,pairs=total,
                   prepared_delta_us=round(delta(ref),6),scaled_delta_us=round(delta(ref)*hits/total,6),
                   observed_delta_us=round(delta(r),6))


def check():
    coverage = read(B/"v174-coverage.csv")
    expected = [(l,s,w) for l in LAYERS for s in STARTS if s>=0 for w in range(3)]
    for r,case in zip(coverage,expected,strict=True):
        assert tuple(int(r[k]) for k in ("layer","start","window"))==case
        a,b,n = (int(r[k]) for k in ("top4","top15","pairs"))
        assert 0<a<=b<=n<=1072 and a<=512
    rows = list(price(coverage))
    assert [{k:str(x) for k,x in r.items()} for r in rows]==read(B/"v174-cost.csv")
    # Two schedules and 15 selected expert numbers. The test rounds every
    # allocation to 256 bytes and places a separate guard after the products.
    meta = (4*(2*(2+1072+256)+15)+255)//256*256
    assert meta+15*PLANE+256<=spare(150512)
    print("Metadata bytes",meta,"and surviving space including fence",spare(150512)-meta-15*PLANE)
    profile = read(B/"v174-compute.csv")
    for planes,arm in ((4,2),(15,4)):
        group = [r for r in rows if r["planes"]==planes]
        assert len(group)==60 and {r["seed"] for r in group}==set(SEEDS)
        print(planes,"planes, coverage %",100*sum(r["hits"] for r in group)/sum(r["pairs"] for r in group),
              "median us, prepared / scaled / observed",
              *(round(median(r[k] for r in group),3) for k in
                ("prepared_delta_us","scaled_delta_us","observed_delta_us")))
        for bits in (4,5):
            measured = [r for r in profile if int(r["gate"])==bits and int(r["arm"]) in (0,arm)]
            def duration(a,first,last):
                return sum(int(r["elapsed_ns"]) for r in measured if int(r["arm"])==a
                           and first<=int(r["index"])<=last)/1000
            print("gate",bits,"three windows, us, original / select / pack / hot / cold / combined",
                  duration(0,9,9),*(duration(arm,i,i) for i in range(9,13)),duration(arm,9,12))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export requires the original routing trace.")
    if sys.argv[1:]:
        data = list(counts())
        save(174,"coverage",data)
        save(174,"cost",list(price(data)))
    check()
