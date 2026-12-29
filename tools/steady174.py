"""Compare steady Q6 grids in the first five timed cases of a bounded Systems capture."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from statistics import median
import subprocess
import sys

from opening58 import B, digest, read
from session59 import idle, NSYS
from strip151 import ARMS, STARTS
from strip173 import route
from tiles94 import save

OFFSETS = STARTS[:5]
DURATION = 40


def command(v):
    exe = Path("build/six173")/("prepared_six.exe" if v==173 else "hot_six.exe")
    return [str(exe),"173"]


def trace(v,base):
    route()
    args = command(v)
    fp, = read(B/f"v{v}-replay.csv")
    assert digest(Path(args[0]).read_bytes())==fp["sha256"]
    assert not list(base.parent.glob(base.name+".*"))
    idle()
    base.with_suffix(".args").write_text(json.dumps([fp,args,DURATION]))
    # A deliberately bounded standalone diagnostic. The profiler owns and
    # terminates only its child replay at the end of the capture interval.
    with base.with_suffix(".log").open("xb") as out:
        subprocess.run([NSYS,"profile","--sample=none","--cpuctxsw=none","-t","cuda",
                        f"--duration={DURATION}","--kill=true","-o",base,*args],
                       stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,check=True)
        subprocess.run([NSYS,"export","--type","sqlite","-o",base.with_suffix(".sqlite"),
                        base.with_suffix(".nsys-rep")],stdout=out,stderr=subprocess.STDOUT,check=True)


def plan():
    for offset in OFFSETS:
        for p in range(-2,12):
            for slot in range(3):
                k = (p+173)%6
                arm = ARMS[slot if p==-2 else (k+(slot if k<3 else -slot))%3]
                yield dict(start=offset,step=p,slot=slot,arm=arm,reps=1 if p==-2 else 3)


def export(v,base):
    fp,args,limit = json.loads(base.with_suffix(".args").read_bytes())
    assert args==command(v) and limit==DURATION and [fp]==read(B/f"v{v}-replay.csv")
    assert digest(Path(args[0]).read_bytes())==fp["sha256"]
    refs = read(B/f"v{v}-compute.csv")
    by_arm = {a:[r for r in refs if r["gate"]=="4" and int(r["arm"])==a] for a in ARMS}
    with closing(sqlite3.connect(f"file:{base.as_posix()}.sqlite?mode=ro",uri=True)) as db:
        names = dict(db.execute("SELECT id,value FROM StringIds"))
        rows = iter(db.execute("""SELECT start,end,streamId,demangledName,gridX,gridY,gridZ,blockX
                                FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"""))
        if v==173:
            assert "prepared_six::prepare" in names[next(rows)[3]]
        last = 0
        stream = None
        for case in plan():
            arm = case["arm"]
            t = dict(other=0,select=0,pack=0,expanded=0,compact=0)
            first = None
            for _ in range(case["reps"]):
                for ref in by_arm[arm]:
                    start,end,s,symbol,x,y,z,b = next(rows)
                    if first is None:
                        first = start
                    if stream is None:
                        stream = s
                    name = names[symbol].replace("(int)","").replace("(bool)","").split("(")[0]
                    assert name==ref["kernel"],(case,name,ref["kernel"])
                    assert str((x,y,z))==ref["grid"] and str((b,1,1))==ref["block"]
                    assert s==stream and end>start>=last
                    last = end
                    i = int(ref["index"])
                    part = "other"
                    if arm and v==174 and 9<=i<=12:
                        part = ("select","pack","expanded","compact")[i-9]
                    elif i==9:
                        part = "expanded" if arm else "compact"
                    t[part] += end-start
            yield dict(**case,**t,gaps=last-first-sum(t.values()))


def check(v):
    rows = read(B/f"v{v}-steady.csv")
    for case,r in zip(plan(),rows,strict=True):
        assert all(str(x)==r[k] for k,x in case.items())
        assert int(r["gaps"])>=0 and int(r["other"])>0
        a = case["arm"]
        assert (int(r["compact"])>0)==(not a or v==174)
        assert (int(r["expanded"])>0)==bool(a)
        for k in ("select","pack"):
            assert (int(r[k])>0)==bool(a and v==174)
    control = {(r["start"],r["step"]):r for r in rows if int(r["step"])>=0 and r["arm"]=="0"}
    for a in ARMS:
        group = [r for r in rows if int(r["step"])>=0 and int(r["arm"])==a]
        assert len(group)==60 and all(sum(r["slot"]==str(i) for r in group)==20 for i in range(3))
        def ms(*keys):
            return round(median(sum(int(r[k]) for k in keys) for r in group)/3e6,5)
        core = ("select","pack","expanded","compact")
        print(v,a,"median ms per strip, overall / other / gaps / grid incl setup / four components",
              ms("other","gaps",*core),ms("other"),ms("gaps"),ms(*core),*(ms(k) for k in core))
        if a:
            def paired(*keys):
                def delta(r):
                    ref = control[r["start"],r["step"]]
                    return sum(int(r[k])-int(ref[k]) for k in keys)/3000
                return round(median(delta(r) for r in group),2)
            print("Paired median changes in us, setup / projections / both / other / gaps / total",
                  paired("select","pack"),paired("compact","expanded"),paired(*core),
                  paired("other"),paired("gaps"),paired(*core,"other","gaps"))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["trace"],["export"]):
        raise SystemExit("Enable assertions. Trace and export require both original binaries.")
    for v in (173,174):
        base = Path(f"profiles/v{v}-steady")
        if sys.argv[1:]==["trace"]:
            trace(v,base)
        if sys.argv[1:]:
            save(v,"steady",list(export(v,base)))
        check(v)
