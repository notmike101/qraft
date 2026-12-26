"""Audit routed down projection timing and replay the Nsight Compute summaries."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys

from opening58 import B, digest, read
from zip60 import COUNTERS

BINARY = "6f36a40029d2c71adf668678f93d0fd98de6365b1742376149aaf2fb2a53b98f"
SEEDS = range(61, 65)
ARMS = {5: 5, 6: 5}


def save(name, rows):
    with (B / f"v61-{name}.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def binary(base):
    meta = json.loads(base.with_suffix(".hash").read_text(encoding="utf-8-sig"))
    assert digest(Path(meta["Path"]).read_bytes()) == meta["Hash"].lower() == BINARY


def export():
    trials, metrics = [], []
    for seed in SEEDS:
        base = Path(f"results/v61-down-{seed}")
        binary(base)
        rows = read(base.with_suffix(".csv"))
        assert all(int(r["seed"]) == seed for r in rows)
        trials.extend(rows)
    for bits, arm in ARMS.items():
        base = Path(f"profiles/v61-down-{bits}")
        binary(base)
        assert json.loads(base.with_suffix(".args").read_text(encoding="utf-8-sig")) == ["61",str(bits),str(arm)]
        units, *rows = read(Path(str(base)+"-raw.csv"))
        assert units["gpu__time_duration.sum"] == "ns"
        assert len(set(r["Process ID"] for r in rows)) == 1
        stages = ("swiglu","matrixExpert","matrixExpert","activateDown","matrixExpert","matrixExpert")
        for i,(stage,r) in enumerate(zip(stages, rows, strict=True)):
            assert stage in r["Kernel Name"] and r["CC"] == "8.6"
            metrics.append(dict(bits=bits, arm=0 if i < 3 else arm, kernel=stage,
                                grid=r["Grid Size"], block=r["Block Size"],
                                **{k:r[name].replace(",","") for k,name in COUNTERS.items()}))
    save("down",trials)
    save("compute",metrics)


def check():
    times = defaultdict(dict)
    rows = read(B/"v61-down.csv")
    assert len(rows) == len(SEEDS)*2*2*12*8
    for r in rows:
        bits, layer, seed, b, i, arm = (int(r[k]) for k in ("bits","layer","seed","batch","pass","arm"))
        assert layer == {5:0,6:25}[bits] and seed in SEEDS and b in (240,256)
        assert 0 < int(r["long_tiles"]) <= b+96 and 0 < int(r["short_tiles"]) <= 256
        assert int(r["exact_floats"]) == b*8*2048 and i in range(12) and arm in range(8)
        bundle = times[bits,b,seed,i]
        assert arm not in bundle and float(r["us"]) > 0
        bundle[arm] = float(r["us"])
    for bits, selected in ARMS.items():
        for b in (256,240):
            t = [times[bits,b,s,i] for s in SEEDS for i in range(12)]
            assert all(len(x)==8 for x in t)
            print(bits,b,"median us",*[round(median(x[a] for x in t),1) for a in range(8)])
            for order in (0,1):
                saved = [100*(1-x[selected]/x[0]) for x in t[order::2]]
                print("reverse",order,"median and worst saved %",round(median(saved),2),round(min(saved),2))
    prof = read(B/"v61-compute.csv")
    assert len(prof) == 12
    for bits, selected in ARMS.items():
        for arm in (0,selected):
            parts = [r for r in prof if int(r["bits"]) == bits and int(r["arm"]) == arm]
            assert [r["kernel"] for r in parts] == ["activateDown" if arm else "swiglu","matrixExpert","matrixExpert"]
            assert parts[2]["grid"] == "(64, 256, 1)"
            assert all(float(r["elapsed_ns"]) > 0 and 0 < float(r["occupancy_pct"]) <= 100 for r in parts)
            print(bits,arm,"instructions and load sectors",*[sum(int(r[k]) for r in parts)
                                                             for k in ("inst","global_ld","local_ld")])


if __name__ == "__main__":
    if sys.argv[1:] == ["export"]:
        export()
    else:
        assert len(sys.argv) == 1
    check()
