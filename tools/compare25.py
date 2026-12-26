"""Check v25 launch geometry, replay timings, actual outputs, and placement."""
from pathlib import Path
from statistics import median
import json
import re
import sqlite3
import sys
from compare16 import process
from compare19 import check
from compare21 import widths
from gates19 import read
from trace_groups import summarize

weights={2:69,3:57,4:87,6:80,8:146}
saved=["v25-"+k for k in ("ref","multi","multi2","ref2")]
live=[f"v4-v25-live-multi-{c}" for c in "ab"]


def pair(labels,agent=False):
    check(labels,agent,"--multi-row","multi")
    widths(labels)


def tiles():
    for trial,arm in (("rows",5),("tune",12)):
        times,layers=read("results/v25-"+trial+".log")
        assert layers=={13:16,14:24}
        print(trial,"candidate",arm)
        for o in (24,96):
            for qs in ((13,),(14,),(13,14)):
                def avg(a):
                    return sum(times[o,b,q,a]*layers[q]*weights[b] for q in qs for b in weights)/sum(weights.values())
                print(o,qs,"us across layers",round(avg(0),2),round(avg(arm),2),
                      "change %",round(100*(avg(arm)/avg(0)-1),2))
            print("all shapes",[(b,q,round(100*(times[o,b,q,arm]/times[o,b,q,0]-1),2)) for q in layers for b in weights])
    times,layers=read("results/v25-gate.log")
    for q in layers:
        for use in (list(weights),[4,6,8],[8]):
            def cost(o,a):
                return sum(weights[b]*times[o,b,q,a] for b in use)
            ranks=[]
            for a in range(1,14):
                d=[round(100*(cost(o,a)/cost(o,0)-1),2) for o in (24,96)]
                ranks.append((max(d),a,d))
            print("gate",q,use,"lowest worst change %, arm and both offsets",sorted(ranks)[:3])
    for trial in "ab":
        text=Path(f"results/v25-hc-{trial}.log").read_text(encoding="utf-8-sig")
        hits=re.findall(r"width=(\d+) mode=(\d+) exact=(\d+) median_us=([\d.]+)",text)
        assert len(hits)==39
        hc={(int(b),int(a)):float(t) for b,a,n,t in hits if int(n)==int(b)*16644}
        assert len(hc)==39
        for b,arm in [(4,1),(6,9),(8,3)]:
            print("HC",trial,b,hc[b,1],hc[b,arm],"us",round(100*(hc[b,arm]/hc[b,1]-1),2),"%")


def traces():
    ref=None
    for arm,kernel in [("ref","pairedDown"),("multi","rowDown")]:
        tag="v25-"+arm+"32"
        base=Path("profiles")/tag
        summarize(tag)
        info=json.loads(base.with_suffix(".hash").read_text(encoding="utf-8-sig"))
        assert info["Hash"].lower()==process("v25-"+arm)[1]["sha256"].lower()
        flags=json.loads(base.with_suffix(".args").read_text(encoding="utf-8-sig"))
        assert flags[flags.index("--vocab")+1]=="32768"
        assert flags.count("--multi-row")==int(arm=="multi")
        args=[arg for arg in flags if arg!="--multi-row"]
        db=sqlite3.connect(base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)
        rows=list(db.execute("""SELECT s.value,k.gridX,k.gridY,k.blockX,k.start,k.end
                 FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName ORDER BY k.start"""))
        for name,n,ms in db.execute("""SELECT s.value,count(*),sum(a.end-a.start)/1.e6
                     FROM CUPTI_ACTIVITY_KIND_RUNTIME a JOIN StringIds s ON a.nameId=s.id
                     WHERE s.value LIKE 'cudaGraphLaunch%' GROUP BY s.value"""):
            print("profiled runtime",name,n,round(ms,3),"ms")
        db.close()
        for width in (4,6):
            durations=[(end-start)/1000 for name,_,ny,_,start,end in rows
                       if name=="downVector" and ny==width]
            assert len(durations)==(156 if width==4 else 78)
            print("HC down width",width,"median/max us",median(durations),max(durations))
        work={"tiledGate":160,kernel:160,"packedHead":4,"jointPanel":160}
        for name,n in work.items():
            selected=[r for r in rows if r[0]==name]
            assert len(selected)==n,name
            print(name,n,"kernels",sum(r[-1]-r[-2] for r in selected)/1e6,"ms")
        gates=[r for r in rows if r[0]=="tiledGate"]
        downs=[r for r in rows if r[0]==kernel]
        for g,d in zip(gates,downs,strict=True):
            b=d[2]//9
            assert d[2]==9*b and g[2]==(8*b+(b+1)//2 if b>=4 else 9*b)
            assert g[1]==128 and d[1]==(128 if arm=="multi" else 512) and g[3]==d[3]==128 and g[-1]<=d[-2]
        print("down CTAs",sum(r[1]*r[2] for r in downs),
              "gate start to down end ms",sum(d[-1]-g[-2] for g,d in zip(gates,downs))/1e6)
        sig=args,[r[:4] for r in rows if r[0] in work and r[0]!=kernel]
        if ref is None: ref=sig
        assert sig==ref


if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    for op in sys.argv[1:]:
        if op=="tiles": tiles()
        elif op=="saved":
            pair(saved)
            assert len({process(k)[1]["sha256"] for k in saved})==1
        elif op=="trace": traces()
        elif op=="fixed":
            pair([f"v4-v23-live-inter-{c}" for c in "ab"]+live)
            assert len({process(k)[1]["sha256"] for k in saved+live})==1
        elif op=="combined":
            from compare18 import compare
            label="agent25-multi-skip"
            pair(["agent24-skip",label],True)
            compare(["agent25-multi",label],True,("--skip-uncertain",))
            assert process(label)[1]["sha256"]==process(live[0])[1]["sha256"]
        elif op=="agent":
            pair(["agent23-inter","agent25-multi"],True)
            assert process("agent25-multi")[1]["sha256"]==process(live[0])[1]["sha256"]
        else: raise ValueError(op)
