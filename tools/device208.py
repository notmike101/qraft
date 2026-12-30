"""Sample GPU settings during the later layers of each independent strip process."""
import csv
from pathlib import Path
import subprocess
from time import monotonic, sleep

FIELDS = "fan.speed,temperature.gpu,clocks.sm,clocks.mem,power.limit,power.draw,utilization.gpu"
EVENTS = ("sw_thermal_slowdown","hw_thermal_slowdown","sw_power_cap","gpu_idle","hw_power_brake_slowdown")


def sample():
    fields = FIELDS + "".join(",clocks_event_reasons."+k for k in EVENTS)
    output = subprocess.check_output(["nvidia-smi","--query-gpu="+fields,"--format=csv,noheader,nounits"],text=True)
    assert len(output.splitlines())==1
    return [v.strip() for v in output.strip().split(",")]


def collect():
    with Path("results/v208-device.csv").open("x",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["seed","elapsed_s","last_flushed_layer",*FIELDS.split(","),*EVENTS])
        for seed in (210,211):
            path = Path(f"results/v208-strip-{seed}.csv")
            begin = None
            deadline = monotonic()+480
            while monotonic()<deadline:
                lines = path.read_bytes().split(b"\n")[:-1] if path.exists() else []
                if len(lines)>=1585:
                    break
                if len(lines)<2 or int(lines[-1].split(b",")[1])<23:
                    sleep(0.5)
                    continue
                if begin is None:
                    begin = monotonic()
                writer.writerow([seed,round(monotonic()-begin,3),int(lines[-1].split(b",")[1]),*sample()])
                f.flush()
                sleep(2)
            else:
                raise TimeoutError(seed)
            print(seed,"completed",flush=True)


def report(export=False):
    from statistics import median
    from opening58 import B,read
    from tiles94 import save
    rows = read(Path("results/v208-device.csv") if export else B/"v208-device.csv")
    if export:
        save(208,"device",rows)
    assert {r["seed"] for r in rows}=={"210","211"}
    for seed in ("210","211"):
        group = [r for r in rows if r["seed"]==seed]
        elapsed = [float(r["elapsed_s"]) for r in group]
        assert elapsed[0]==0 and all(y>x for x,y in zip(elapsed,elapsed[1:]))
        assert all(float(r["power.limit"])==350 and 23<=int(r["last_flushed_layer"])<=39 for r in group)
        assert all(r[k] in ("Active","Not Active") for r in group for k in EVENTS)
        print(seed,"samples",len(group),"events",{k:sum(r[k]=="Active" for r in group) for k in EVENTS})
        for k in ("fan.speed","temperature.gpu","clocks.sm","power.draw","utilization.gpu"):
            v = [float(r[k]) for r in group]
            print(k,min(v),median(v),max(v))
        high = [r for r in group if float(r["utilization.gpu"])>=95]
        print("high utilization",len(high),"SW thermal",sum(r["sw_thermal_slowdown"]=="Active" for r in high))


def monitor():
    def running():
        exe = "v4-v209-session.exe"
        return exe in subprocess.check_output(["tasklist","/FI","IMAGENAME eq "+exe,"/NH"],text=True)
    if not running():
        raise RuntimeError("Start the v209 capture before sampling")
    with Path("benchmarks/v209-device.csv").open("x",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["elapsed_s",*FIELDS.split(","),*EVENTS])
        begin = monotonic()
        while running():
            writer.writerow([round(monotonic()-begin,3),*sample()])
            f.flush()
            sleep(2)


def review():
    from statistics import median
    from opening58 import B,read
    rows = read(B/"v209-device.csv")
    elapsed = [float(r["elapsed_s"]) for r in rows]
    assert 0<=elapsed[0]<1 and all(y>x for x,y in zip(elapsed,elapsed[1:]))
    assert all(float(r["power.limit"])==350 for r in rows)
    assert all(r[k] in ("Active","Not Active") for r in rows for k in EVENTS)
    for group in (rows,[r for r in rows if float(r["utilization.gpu"])>=95]):
        print(len(group),"samples", {k:sum(r[k]=="Active" for r in group) for k in EVENTS})
        for k in ("fan.speed","temperature.gpu","clocks.sm","power.draw","utilization.gpu"):
            vals = [float(r[k]) for r in group]
            print(k,min(vals),median(vals),max(vals))


if __name__=="__main__":
    import sys
    if not __debug__ or sys.argv[1:] not in ([],["sample"],["export"],["monitor"],["review"]):
        raise SystemExit("Enable assertions. Optional sample, export, monitor or review")
    if sys.argv[1:]==["sample"]:
        collect()
    elif sys.argv[1:]==["monitor"]:
        monitor()
    elif sys.argv[1:]==["review"]:
        review()
    else:
        report(bool(sys.argv[1:]))
