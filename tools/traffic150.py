"""Estimate timing sensitivity to PCIe weight transfers from matched runs.

Reconstruct cold expert page-ins in causal layer order on the CPU. Abort if
the six byte and miss totals do not agree with GPU measurements. No timing
or routing data from this script enters the engine.
"""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from locality import weights


def extract(folder, prefix):
    return [s for s in (folder / "log.txt").read_text().splitlines() if s.startswith(prefix+" ")]


def initial_residents(counts,slots,args):
    resident = np.argsort(np.argsort(-counts,axis=1,kind="stable"),axis=1)<slots
    if "--pool-rank" in args:
        for a,b in ((0,16),(16,24),(24,40)):
            order=np.argsort(-counts[a:b].ravel(),kind="stable")
            resident[a:b]=False
            resident[a:b].flat[order[:(b-a)*slots]]=True
    assert int(resident.sum())==40*slots
    return resident


def study(label):
    root = Path("results")
    folder = root / label
    trace = root / "v2-interleave"
    assert extract(folder,"prompt_ids") == extract(trace,"prompt_ids")
    assert extract(folder,"generated_ids") == extract(trace,"generated_ids")
    args = json.loads((folder / "identity.json").read_text())["args"]
    hist = np.fromfile(args[args.index("--routing-prior")+1],np.int32)
    decay = np.float32(args[args.index("--cache-decay")+1])
    slots = int(extract(folder,"bank_init")[0].split()[1].split("=")[1])
    counts = hist[3:].reshape(40,256)
    heat = (counts * (2./hist[2])).astype(np.float32)
    resident = initial_residents(counts,slots,args)
    ms = [np.diff([float(x) for x in s.split()[1:]]) for s in extract(folder,"visible_ms")]
    with (folder / "timings.csv").open() as f:
        results = list(csv.DictReader(f))
    assert len(results)==len(ms)==6
    series = []
    for r, data in enumerate(results):
        accesses = np.fromfile(trace / f"access-{r}",np.int32).reshape(-1,5440)[:,:320].reshape(-1,40,8)
        traffic = np.zeros(len(accesses),np.int64)
        missed = 0
        for step, request in enumerate(accesses):
            for layer, row in enumerate(request):
                heat[layer] *= decay
                heat[layer,row] += 1
                n = 8 - np.count_nonzero(resident[layer,row])
                if not n:
                    continue
                missed += n
                traffic[step] += weights[layer]*n
                lo,hi = (0,16) if layer<16 else (16,24) if layer<24 else (24,40)
                resident[layer,row] = False
                for _ in range(n):
                    pool = resident[lo:hi]
                    victim = np.argmin(np.where(pool,heat[lo:hi],np.inf))
                    pool.flat[victim] = False
                resident[layer,row] = True
        print(data["seed"], "misses", missed, data["misses"], "payload", traffic.sum(), data["link_bytes"])
        assert missed == int(data["misses"]) and traffic.sum() == int(data["link_bytes"])
        assert len(ms[r]) == len(traffic)-1
        series.append(traffic[:-1]/1e6)
    for part, indices in (("first", [0]), ("warm", range(1,6))):
        sizes = np.concatenate([series[i] for i in indices])
        gaps = np.concatenate([ms[i] for i in indices])
        # Exclude the first interval from each process (graph capture).
        if part == "first":
            gaps = gaps[1:]
            sizes = sizes[1:]
        no_load = gaps[sizes==0]
        rate, intercept = np.polyfit(sizes, gaps, 1)
        print(part,"n", len(gaps), "no miss n",len(no_load),
              "no miss mean ms %.5f median %.5f" % (no_load.mean(),np.median(no_load)),
              "linear fit ms %.5f + %.5f x MB" % (intercept,rate))


if __name__ == "__main__":
    study(sys.argv[1])