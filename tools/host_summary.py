"""Compare coarse Windows process samples and device telemetry inside each phase."""
import csv
import datetime
import json
import re
import statistics as st
import sys
from pathlib import Path


def summary(name):
    root = Path("results") / name
    meta = json.loads((root / "identity.json").read_text())
    start = datetime.datetime.fromisoformat(meta["started"])
    log = (root / "log.txt").read_text()
    load = float(re.search(r"load_ms=([0-9.]+)", log)[1]) / 1000
    pre = float(re.search(r"prefill_ms=([0-9.]+)", log)[1]) / 1000
    with (root / "host.csv").open() as f:
        host = [[float(v) if v else None for v in row] for row in list(csv.reader(f))[1:]]
    with (root / "gpu.csv").open() as f:
        gpu = [[(datetime.datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f")-start).total_seconds(),
                *map(float, row[1:])] for row in list(csv.reader(f))[1:]]
    print(name, 'host samples', len(host), 'GPU samples', len(gpu))
    print("peak working set, peak private, min available, physical GiB",
          *[round(func(x[i] for x in host)/2**30, 3)
            for i, func in [(2,max), (3,max), (4,min), (5,max)]])
    with (root / "wddm.csv").open() as f:
        process = [[float(r["seconds"]), int(r["dedicated"]), int(r["shared"])]
                   for r in csv.DictReader(f)]
    if not process or not any(r[1] for r in process):
        raise ValueError(f"{name}: missing WDDM process samples")
    print("WDDM process samples, peak dedicated and shared GiB", len(process),
          *[round(max(r[i] for r in process)/2**30, 3) for i in (1, 2)])
    # Allow for process and CUDA initialization, prefill transition and shutdown.
    # Bounds are approximate and intentionally exclude phase transitions.
    for phase,a,b in [('load',.5,load-.5), ('prefill',load+2,load+pre-1),
                      ('generation',load+pre+2,load+pre+10)]:
        h = [x for x in host if a<=x[0]<=b]
        g = [x for x in gpu if a<=x[0]<=b]
        if len(h)<2 or not g:
            print(phase, "insufficient samples")
            continue
        cores = [(y[1]-x[1])/(y[0]-x[0]) for x,y in zip(h,h[1:])]
        print(phase, "samples",len(h),len(g),"CPU logical cores mean/peak",
              round((h[-1][1]-h[0][1])/(h[-1][0]-h[0][0]),3),round(max(cores),3),
              "GPU median %/W/MHz", *[round(st.median(x[i] for x in g),1) for i in [2,4,5]])
        # The device-wide link state is sampled independently of NVML TX/RX.
        links = sorted({(int(x[7]), int(x[8])) for x in g if x[2] > 0})
        print("  active PCIe generation x lanes", ", ".join(f"{gen}x{lanes}" for gen, lanes in links))
        for i, k in [(6,'TX'),(7,'RX')]:
            vals = [x[i]/1024 for x in h if x[i] is not None]
            if vals:
                print('  GPU',k,'sample median/max MiB/s',round(st.median(vals),2),round(max(vals),2))


if __name__ == '__main__':
    for name in sys.argv[1:]:
        summary(name)
