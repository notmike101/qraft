"""Retest v204 arm 3 on both sides of the production control, without other arms."""
import csv
from pathlib import Path
from statistics import median
import sys

from basalt70 import instructions
from carry203 import ORDER, SAMPLES_ORDER, weighted
from opening58 import B, read
from sites202 import verify
from tiles94 import save

EXE = Path("build/phase201/loop_pair.exe")


def match(exe,version,pair):
    verify(exe)
    code = read(B/f"v{version}-instructions.csv")
    names = [r["symbol"] for r in code if not pair or "ELi16ELi8ELi4E" in r["symbol"]
             or "ELi16ELi4ELi3E" in r["symbol"]]
    assert len(names)==(8 if not pair else 4)
    assert instructions(exe,names)=={r["symbol"]:(int(r["instructions"]),r["sha256"])
                                     for r in code if r["symbol"] in names}


def events():
    for seed in range(4):
        with Path(f"results/v205-{seed}.log").open() as f:
            yield from csv.DictReader(f)


def summarize(rows):
    rows = iter(rows)
    for seed in range(4):
        samples = {}
        for p in range(24):
            for j in range(9):
                phase,key,t,l,n,m = SAMPLES_ORDER[8-j if seed%2 else j]
                off = (p+seed)%4
                order = ORDER[3-off if seed%2 else off]
                us,clocks = [[],[]],[[],[]]
                for slot,arm in enumerate(order):
                    r = next(rows)
                    assert [int(r[k]) for k in ("seed","token","layer","inputs","outputs",
                            "exact","pass","slot","arm")]==[seed,t,l,n,m,m*256,p,slot,arm]
                    u = float(r["us"])
                    before,after = int(r["before_mhz"]),int(r["after_mhz"])
                    assert 0<u<10000 and min(before,after)>0
                    us[arm%2].append(u)
                    clocks[arm%2].extend([before,after])
                a,b = map(median,us)
                ca,cb = map(median,clocks)
                samples.setdefault((phase,key),[]).append((order[0]%2,a,b,ca,cb))
        for (phase,key),obs in samples.items():
            for i,side in enumerate(("control_first","candidate_first","all")):
                group = [s for s in obs if i==2 or s[0]==i]
                assert len(group)==(24 if i==2 else 12)
                changes = [100*(b/a-1) for _,a,b,_,_ in group]
                yield dict(seed=seed,direction="reverse" if seed%2 else "forward",phase=phase,
                           projection=key,arm=3,order=side,groups=len(group),
                           control_us=round(median(x[1] for x in group),5),
                           candidate_us=round(median(x[2] for x in group),5),
                           control_mhz=median(x[3] for x in group),candidate_mhz=median(x[4] for x in group),
                           faster=sum(x<0 for x in changes),change_pct=round(median(changes),6))
    assert next(rows,None) is None

def estimate(stats):
    for seed in range(4):
        group = [r for r in stats if r["seed"]==seed]
        for row in weighted(group,arms=(3,),directions=(group[0]["direction"],)):
            yield dict(seed=seed,**row)


def report(export):
    rows = list(events()) if export else read(B/"v205-events.csv")
    stats = list(summarize(rows))
    sums = list(estimate(stats))
    for name,items in (("events",rows),("summary",stats),("weighted",sums)):
        if export:
            save(205,name,items)
        assert read(B/f"v205-{name}.csv")==[{k:str(v) for k,v in r.items()} for r in items]
    for seed in range(4):
        obs = [r for r in stats if r["seed"]==seed and r["order"]=="all"]
        print(seed,"medians (%)",[(key,round(median(r["change_pct"] for r in obs if r["projection"]==key),3))
                                  for key in ("gdn","qsa","out")],
              "weighted seconds",[r["estimated_delta_s"] for r in sums if r["seed"]==seed and r["order"]=="all"])
    for order in ("all","control_first","candidate_first"):
        changes = [r["estimated_delta_s"] for r in sums if r["order"]==order]
        print(order,min(changes),max(changes))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["verify"],["export"]):
        raise SystemExit("Enable assertions and use optional verify|export")
    if sys.argv[1:]:
        match(EXE,204,True)
        match(Path("build/phase201/carry_q8.exe"),203,False)
    if sys.argv[1:]!=["verify"]:
        report(bool(sys.argv[1:]))
