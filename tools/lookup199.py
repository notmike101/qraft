"""Build a private GPU lookup fixture or validate public v199 timings."""
import json
from pathlib import Path
from statistics import median
import sys

from opening58 import B, digest, read
from phase198 import CALIBRATION, LABEL, POLICIES, replay
from tiles94 import save


def fixture():
    import numpy as np
    from demand21 import ROOT, read_routes
    trace = ROOT/(LABEL+"-routes.bin")
    root = ROOT/LABEL
    expected = {r["item"]:r["sha256"] for r in read(B/"v126-checks.csv")}
    assert digest(trace.read_bytes())==expected["verification_routes"]
    assert digest((ROOT/"v4-answers/routing.bin").read_bytes())==CALIBRATION
    # read_routes passes the original ordered IDs to the optional collector.
    class Collector:
        def __init__(self):
            self.layers = []

        def update(self, item):
            if getattr(item,"ndim",0)==2:
                self.layers.append(item)

    ordered = Collector()
    seq,cap,_,_,_,p,h = read_routes(trace,(root/"log.txt").read_text(),
                                     json.loads((root/"agent.json").read_bytes()),
                                     protected=0,ordered=ordered)
    assert len(ordered.layers)==160
    prior = (p+.001*h)/1.001
    rank = np.argsort(np.argsort(-prior,axis=1,kind="stable"),axis=1)
    init = cap.astype("<i4").tobytes()+rank.astype("<i4").tobytes()+np.float32(256*prior).tobytes()
    arms = [replay(seq,cap,prior,k) for k in POLICIES[:3]]
    phases = read(B/"v198-phase.csv")
    counts = np.zeros((3,8,40),np.int64)
    rows = []
    for turn in range(4):
        layers = np.stack(ordered.layers[40*turn:40*(turn+1)])
        pos = 0
        for phase in (2*turn,2*turn+1):
            for step,demand in enumerate(seq[phase]):
                width = int(demand[0].sum())//8
                ids = np.zeros((40,64),np.uint8)
                ids[:,:8*width] = layers[:,pos:pos+width].reshape(40,-1)
                pos += width
                fills = []
                for m,arm in enumerate(arms):
                    a,b,w,miss = next(arm)
                    assert (a,b,w)==(phase,step,width)
                    counts[m,phase] += miss
                    fills.append(miss.astype(np.uint8))
                rows.append(np.array([phase,width],"<i4").tobytes()+ids.tobytes()+np.stack(fills).tobytes())
        assert pos==layers.shape[1]
    assert len(rows)==2696 and all(next(a,None) is None for a in arms)
    for m in range(3):
        for phase in range(8):
            key = ("input","verify")[phase%2]+"_fills"
            for l,n in enumerate(counts[m,phase]):
                r = phases[m*160+(phase//2)*40+l]
                assert (r["policy"],int(r["turn"]),int(r["layer"]),int(r[key]))==(POLICIES[m],phase//2,l,n)
    data = init+b"".join(rows)
    assert digest(data)=="6f9ef63fb6b223c1dc58a5624ff570bd92be991d3378aceafe13f5a0b934b10a"
    print(len(data),digest(data))
    (ROOT/"lookup199.bin").write_bytes(data)

def profile(v):
    from collections import defaultdict
    from contextlib import closing
    import sqlite3

    source = Path(f"results/v{v}-lookup.sqlite")
    steps = read(B/"v126-intersections.csv")
    assert len(steps)==2696 and source.is_file()
    with closing(sqlite3.connect(source)) as db:
        spans = iter(db.execute("""select start,end,value from CUPTI_ACTIVITY_KIND_KERNEL
            join StringIds on id=shortName order by start"""))
        end = 0
        for mode in range(3):
            groups = defaultdict(list)
            for r in steps:
                start,stop,name = next(spans)
                assert name=="prepare" and stop>start and start>=end-160
                end = stop
                key = (r["phase"],r["width"])
                for _ in range(40):
                    start,stop,name = next(spans)
                    # Adjacent timestamps in the serial graph overlapped by
                    # up to 160 ns. Keep raw duration sums, never exclusive time.
                    assert name=="lookupBank" and stop>start and start>=end-160
                    groups[key].append(stop-start)
                    end = stop
            for (phase,width),times in sorted(groups.items()):
                yield dict(mode=mode,phase=phase,width=width,calls=len(times),
                           total_ns=sum(times),median_ns=median(times))
        assert next(spans,None) is None


def check(v):
    from collections import Counter
    counts = Counter((r["phase"],r["width"]) for r in read(B/"v126-intersections.csv"))
    schedule = ["012","210","120","021","201","102"]
    records = iter(read(B/f"v{v}-lookup.csv"))
    for order in ("forward","reverse"):
        times = [[],[],[]]
        for j,s in enumerate(["012","012"]+schedule,-2):
            for m in map(int,s if order=="forward" else s[::-1]):
                r = next(records)
                assert (r["order"],int(r["round"]),int(r["mode"]))==(order,j,m)
                assert int(r["fills"])==(8972,8391,8256)[m]
                ms = float(r["ms"])
                assert 0<ms<1e5
                if j>=0:
                    times[m].append(ms)
        for k,t in zip(POLICIES,times):
            print(v,order,k,"ms min, median, max",min(t),median(t),max(t))
        print("blend minus row aging, ms",*(round(a-b,4) for a,b in zip(times[2],times[1])))
    assert next(records,None) is None
    rows = iter(read(B/f"v{v}-kernels.csv"))
    for mode in range(3):
        sums = Counter()
        for key,n in sorted(counts.items()):
            r = next(rows)
            assert (r["phase"],r["width"])==key and int(r["mode"])==mode
            assert int(r["calls"])==n*40 and float(r["median_ns"])>0
            sums[key[0]] += int(r["total_ns"])
        print(v,POLICIES[mode],"Systems kernel ms",sum(sums.values())/1e6,sums)
    assert next(rows,None) is None


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["fixture"],["export"]):
        raise SystemExit("Run with assertions enabled and optional fixture or export.")
    if sys.argv[1:]==["fixture"]:
        fixture()
    else:
        for v in (199,200):
            if sys.argv[1:]==["export"]:
                rows = [r for order in ("forward","reverse")
                        for r in read(Path(f"results/v{v}-{order}.csv"))]
                save(v,"lookup",rows)
                save(v,"kernels",list(profile(v)))
            check(v)
