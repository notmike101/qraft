"""Compare independent launches with separate request and process accounting."""
from pathlib import Path
import csv
import re
import sys
from dynamic225 import read, ROOT


def parse(path):
    for line in path.read_text().splitlines():
        if line.startswith("ple_mode="):
            yield dict(re.findall(r"(\w+)=([\w.]+)",line))


def save(file,rows):
    with open(file,"x",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def host(version):
    rows = []
    for path in sorted(ROOT.glob(f"cpu{version}-*.log")):
        text = path.read_text().splitlines()
        stages = list(parse(path))
        setup, = [float(line.split("=")[1]) for line in text if line.startswith("setup_ms=")]
        passes = [dict(re.findall(r"(\w+)=([\w.]+)",line)) for line in text if line.startswith("pass=")]
        assert len(passes)==2 and len(stages)==8
        for i,p in enumerate(passes):
            assert int(p["exact"])==(int(p["prefix"])+int(p["scalar"]))*1152
            for stage in stages[2+3*i:4+3*i]:
                rows.append(dict(name=path.stem,setup_ms=setup,setup_bytes=stages[1]["bytes"],**p,**stage))
    save(f"benchmarks/v{version}-host.csv",rows)


def gpu(names):
    rows,metrics = [],[]
    ref = list(read("q225-fixed-a"))
    for name in names:
        path = ROOT/name
        sample = list(read(name))
        for p,q in zip(ref,sample,strict=True):
            for key in ("seed","prompt_sha256","ids_sha256","output_sha256","eos","visible","accepted","rounds","proposals"):
                assert p[key]==q[key],(name,key)
        phases = list(parse(path/"log.txt"))
        assert [p["phase"] for p in phases]==["start","load","prefix"]+["turn"]*6
        rows.extend(dict(name=name,order=i,**p) for i,p in enumerate(phases))
        with (path/"host.csv").open() as f:
            samples = list(csv.DictReader(f))
        with (path/"gpu.csv").open() as f:
            gpu = list(csv.DictReader(f,skipinitialspace=True))
        with (path/"wddm.csv").open() as f:
            wddm = list(csv.DictReader(f))
        active = [r for r in gpu if float(r["utilization.gpu [%]"])>=90]
        def avg(k):
            return sum(float(r[k]) for r in active)/len(active)
        rate = sum(int(t["visible"])-1 for t in sample)*1000/sum(t["elapsed_ms"] for t in sample)
        metrics.append(dict(name=name,mode=phases[1]["ple_mode"],sha256=sample[0]["exe_sha256"],
                            wall_s=sample[0]["wall_s"],load_ms=sample[0]["load_ms"],prefill_ms=sample[0]["prefill_ms"],
                            ttft_ms=sample[0]["ttft_ms"],pooled_tps=rate,min_tps=min(float(t["gen_tps"]) for t in sample),
                            free_MiB=min(int(t["free"]) for t in sample)/2**20,
                            peak_ws_MiB=max(int(t["working_set"]) for t in samples)/2**20,
                            peak_private_MiB=max(int(t["private_bytes"]) for t in samples)/2**20,
                            min_system_GiB=min(int(t["system_available"]) for t in samples)/2**30,
                            peak_dedicated_MiB=max(int(t["dedicated"]) for t in wddm)/2**20,
                            active_clock=avg("clocks.current.sm [MHz]"),active_watts=avg("power.draw [W]")))
        print(name,metrics[-1]["wall_s"],metrics[-1]["prefill_ms"],rate)
    assert len({m["sha256"] for m in metrics})==1
    save("benchmarks/v226-phases.csv",rows)
    save("benchmarks/v226-app.csv",metrics)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    if sys.argv[1:]==["host"]:
        host(226)
    elif sys.argv[1:]==["striped"]:
        host(227)
    else:
        gpu(sys.argv[1:])
