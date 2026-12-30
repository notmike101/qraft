"""Locate the window costs the 16-route probe can change in a v105 review."""
from collections import Counter, defaultdict
from contextlib import closing
import re
import sqlite3
from statistics import median
import sys

from opening58 import B, read
from session105 import BASE
from tiles94 import save

ORDER = ("distribute","scheduleTails","group","stageGate","gateGrid","gateGrid",
         "panelProjection","stageGate","panelProjection","project","project","matrixExpert")
STAGES = ("list","tails","group","inputs","gate32","gate16","gate8","tail_inputs","gate4",
          "down16","down8","down4")
FORMATS = ((4,5),(4,6),(5,5),(5,6))


def stages(triple):
    return (*STAGES[:5],"gate24",*STAGES[5:]) if triple else STAGES


def shapes(gate,down,triple=False,*,wide=False,ten=False):
    layout = ((48,1,256),(1,1,256),(1,1,32),(8,3264,256),(64,408,128),(64,256,128),
            (32 if gate==4 else 64,256,128),(8,256,256),(32,256,128),(128,816,128),
            (64 if down==5 else 128,256,128),(64,256,128))
    if ten:
        assert not wide and not triple
        return ((80,1,256),*layout[1:3],(8,5312,256),(64,664,128),
                *layout[5:9],(128,1328,128),*layout[10:])
    if wide:
        assert not triple
        return ((64,1,256),*layout[1:3],(8,4288,256),(64,536,128),
                *layout[5:9],(128,1072,128),*layout[10:])
    return (*layout[:5],(64,256,128),*layout[5:]) if triple else layout


def order(folded,triple=False):
    if triple:
        assert not folded
        return (*ORDER[:5],"residual","residual","residual",*ORDER[7:])
    if not folded:
        return ORDER
    return (*ORDER[:4],"storeGrid","storeGrid",*ORDER[6:9],"foldedPair",*ORDER[10:])


def capture(base=BASE,version=105,fold_q6=False,triple=False,*,mixed=False,paired=None):
    assert paired is None or (paired in ("down","both") and mixed and not fold_q6 and not triple)
    sequence = order(False,triple)
    steps = stages(triple)
    assert not (fold_q6 and triple)
    uri = base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        names = dict(db.execute("SELECT id,value FROM StringIds"))
        ids = [i for i,name in names.items() if name in sequence or name in order(True)
               or (paired and name in ("stage","product"))]
        sweeps = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='prefill layer sweep' ORDER BY start")
        for (a,b),sweep in zip(sweeps,read(B/f"v{version}-sweeps.csv"),strict=True):
            assert b-a==int(sweep["span_ns"])
            query = """SELECT start,end,streamId,shortName,demangledName,gridX,gridY,gridZ,blockX
                      FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start>=? AND end<=? AND shortName IN ("""
            query += ",".join("?" for _ in ids)+") ORDER BY start"
            active = {}
            ordinal = 0
            last = a
            for start,end,stream,short,long,x,y,z,threads in db.execute(query,(a,b,*ids)):
                if names[short]=="distribute" and (x==48 or (mixed and x in (64,80))):
                    assert not active and start>=last
                    active[stream] = []
                if stream not in active:
                    continue
                group = active[stream]
                assert end>=last and end>start and z==1
                last = end
                group.append((start,end,names[long],(x,y,threads),names[short]))
                if len(group)<len(sequence):
                    continue
                def kind(i,prefix):
                    symbol = group[i][2]
                    assert symbol.startswith("void "+prefix+"<")
                    return int(re.findall(r"\(int\)(\d+)",symbol)[0])-8
                size = group[0][3][0]//8
                namespace = {8:"eight_window::",10:"ten_window::"}.get(size)
                gate_ns = namespace or "quad_routes::"
                down_ns = namespace or "compact_down::"
                down = kind(steps.index("down8"),down_ns+"project")
                folded = fold_q6 and down==6
                kernels = list(order(folded,triple))
                if paired=="both" and size==8:
                    kernels[3:6] = ["stage","project","project"]
                    gate_ns = "folded_gate::"
                    assert group[3][2].startswith("void folded_gate::stage<(int)2>")
                    for idx,width in ((4,32),(5,16)):
                        args = list(map(int,re.findall(r"\(int\)(\d+)",group[idx][2])))
                        assert args[1:3]==[width,2]
                if paired and size==8 and down==6:
                    kernels[steps.index("down16")] = "product"
                assert [k[4] for k in group]==kernels
                gate = kind(4,gate_ns+kernels[4])
                assert (gate,down) in FORMATS
                if triple:
                    for j,width in enumerate((24,16,8),5):
                        assert kind(j,"triple_gate::residual")==gate
                        assert int(re.findall(r"\(int\)(\d+)",group[j][2])[2])==width
                else:
                    assert kind(5,gate_ns+kernels[5])==gate
                j = steps.index("down16")
                if kernels[j]=="product":
                    assert group[j][2].startswith("void six_pair::product<(int)2>")
                else:
                    assert kind(j,down_ns+kernels[j])==down
                assert tuple(k[3] for k in group)==shapes(gate,down,triple,wide=size==8,ten=size==10)
                yield dict(start_token=sweep["start_token"],ordinal=ordinal,gate=gate,down=down,
                           **(dict(chunks=size) if mixed else {}),
                           span_ns=end-group[0][0],
                           overlap_ns=sum(max(0,b[1]-c[0]) for b,c in zip(group,group[1:])),
                           gap_ns=sum(max(0,c[0]-b[1]) for b,c in zip(group,group[1:])),
                           **{k+"_ns":r-l for k,(l,r,_,_,_) in zip(steps,group,strict=True)})
                ordinal += 1
                del active[stream]
            assert not active


def verify(windows,version=105,fold_q6=False,triple=False,*,mixed=False):
    steps = stages(triple)
    data = iter(windows)
    # Full windows use a 48-, 64- or 80-block list launch. Check each shape
    # against the independent aggregate for that sweep.
    unique = {"distribute","group","stageGate","gateGrid","project","storeGrid","foldedPair","residual"}
    totals = defaultdict(Counter)
    for sweep in read(B/f"v{version}-sweeps.csv"):
        start = sweep["start_token"]
        counts = Counter()
        times = Counter()
        chunks = int(sweep["chunks"])
        expected = Counter({6:chunks//6})
        if mixed and version in (154,162):
            from window152 import windows as split
            expected = Counter(n for n in split(chunks) if n>1)
        elif mixed:
            expected = Counter({8:chunks//8,6:(chunks%8)//6})
        by_size = Counter()
        for ordinal in range(sum(expected.values())*38):
            r = next(data)
            size = int(r["chunks"]) if mixed else 6
            assert size in expected
            by_size[size] += 1
            assert r["start_token"]==start and int(r["ordinal"])==ordinal
            pair = int(r["gate"]),int(r["down"])
            assert pair in FORMATS
            durations = [int(r[k+"_ns"]) for k in steps]
            assert min(durations)>0 and min(int(r["gap_ns"]),int(r["overlap_ns"]))>=0
            assert sum(durations)-int(r["overlap_ns"])+int(r["gap_ns"])==int(r["span_ns"])
            totals[pair].update(windows=1,span=int(r["span_ns"]),down=int(r["down16_ns"]),
                                gate=sum(durations[4:steps.index("gate8")]))
            kernels = order(fold_q6 and pair[1]==6,triple)
            for name,shape,ns in zip(kernels,shapes(*pair,triple,wide=size==8,ten=size==10),durations,strict=True):
                counts[name,shape]+=1
                times[name,shape]+=ns
        assert by_size==Counter({k:v*38 for k,v in expected.items()})
        assert sum(times.values())<=int(sweep["busy_ns"])
        saved = {(r["kernel"],tuple(int(r[k]) for k in ("grid_x","grid_y","block_x"))):r
                 for r in read(B/f"v{version}-shapes.csv") if r["start_token"]==start}
        for key,calls in counts.items():
            if key[0] in unique:
                assert int(saved[key]["calls"])==calls and int(saved[key]["elapsed_ns"])==times[key]
    assert next(data,None) is None
    if mixed:
        count = 77 if version in (154,162) else 94
        assert {p:t['windows'] for p,t in totals.items()}=={(4,5):14*count,(4,6):8*count,(5,6):16*count}
        return totals
    assert {p:t["windows"] for p,t in totals.items()}=={(4,5):1750,(4,6):1000,(5,6):2000}
    return totals


def report(totals,v):
    stats = read(B/f"v{v}-summary.csv")
    if v==110:
        print("v110 failed control identity. Exclude its timing estimates.")
    print("v",v,"gate/down, windows, joined s, gate32+16 s, down16 s, estimated savings by order s")
    estimates = Counter()
    for pair,t in sorted(totals.items()):
        rows = [r for r in stats if (int(r["gate"]),int(r["down"]))==pair]
        savings = [-t["span"]*median(float(r["change_pct"]) for r in rows if int(r["reverse"])==order)/1e11
                   for order in (0,1)] if rows else []
        print(pair,t["windows"],*(round(t[k]/1e9,4) for k in ("span","gate","down")),
              [round(x,4) for x in savings] if rows else "untested")
        if pair[1]==6 and v!=110:
            assert len(savings)==2
            estimates.update(dict(enumerate(savings)))
    if estimates:
        print("Q6 only, estimated seconds saved by order",*(round(estimates[i],4) for i in (0,1)))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions and optionally specify export")
    if sys.argv[1:]:
        windows = list(capture())
        verify(windows)
        save(110,"windows",windows)
    totals = verify(read(B/"v110-windows.csv"))
    for version in (109,110,111):
        report(totals,version)
