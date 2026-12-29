"""Account for Q6 preparation and use on the live stream without Compute's kernel replays."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

from opening58 import B, digest, read
from session59 import idle, NSYS
from strip173 import route
from tiles94 import save


def stem(v,bits):
    return Path(f"profiles/v{v}-window-{bits}")


def trace(v,bits):
    exe = Path("build/six173")/("prepared_six.exe" if v==173 else "hot_six.exe")
    fingerprint, = read(B/f"v{v}-replay.csv")
    assert digest(exe.read_bytes())==fingerprint["sha256"]
    route()
    base = stem(v,bits)
    assert not list(base.parent.glob(base.name+".*"))
    args = [str(exe),"173",str(bits)]
    idle()
    base.with_suffix(".args").write_text(json.dumps([fingerprint,args]))
    with base.with_suffix(".log").open("xb") as out:
        subprocess.run([NSYS,"profile","--sample=none","--cpuctxsw=none","--capture-range=cudaProfilerApi",
                        "--capture-range-end=stop","-t","cuda","-o",base,*args],
                       stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,check=True)
        subprocess.run([NSYS,"export","--type","sqlite","-o",base.with_suffix(".sqlite"),
                        base.with_suffix(".nsys-rep")],stdout=out,stderr=subprocess.STDOUT,check=True)


def export(v,bits):
    base = stem(v,bits)
    fp,args = json.loads(base.with_suffix(".args").read_bytes())
    assert [fp]==read(B/f"v{v}-replay.csv") and digest(Path(args[0]).read_bytes())==fp["sha256"]
    assert args[1:]==["173",str(bits)]
    refs = [r for r in read(B/f"v{v}-compute.csv") if int(r["gate"])==bits]
    with closing(sqlite3.connect(f"file:{base.as_posix()}.sqlite?mode=ro",uri=True)) as db:
        names = dict(db.execute("SELECT id,value FROM StringIds"))
        rows = list(db.execute("""SELECT start,end,streamId,demangledName,gridX,gridY,gridZ,blockX
                                FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"""))
        assert len({r[2] for r in rows})==1
        last = rows[0][0]
        for ref,(start,end,_,name,x,y,z,b) in zip(refs,rows,strict=True):
            symbol = names[name].replace("(int)","").replace("(bool)","").split("(")[0]
            assert symbol==ref["kernel"],(symbol,ref["kernel"])
            assert (str((x,y,z)),str((b,1,1)))==(ref["grid"],ref["block"])
            assert end>start>=last
            yield dict(gate=bits,arm=ref["arm"],window=ref["window"],index=ref["index"],
                       kernel=symbol,ns=end-start,before_ns=start-last)
            last = end


def check(v):
    rows = read(B/f"v{v}-windows.csv")
    for r,ref in zip(rows,read(B/f"v{v}-compute.csv"),strict=True):
        assert all(r[k]==ref[k] for k in ("gate","arm","window","index","kernel"))
        assert int(r["ns"])>0 and int(r["before_ns"])>=0
    for a in (0,2,4):
        group = [r for r in rows if int(r["arm"])==a]
        last = 12 if v==174 and a else 9
        def us(lo,hi,key="ns"):
            return sum(int(r[key]) for r in group if lo<=int(r["index"])<=hi)/1000
        print(v,a,"six windows us. total kernels, gaps incl memsets, Q6 grid incl setup, stages",
              us(0,14),us(0,14,"before_ns"),us(9,last),[us(i,i) for i in range(9,last+1)])


if __name__=="__main__":
    if not __debug__ or len(sys.argv) not in (2,3) or sys.argv[1] not in ("173","174"):
        raise SystemExit("Use assertions. Supply 173 or 174, optionally followed by trace or export.")
    v = int(sys.argv[1])
    if len(sys.argv)==3:
        assert sys.argv[2] in ("trace","export")
        if sys.argv[2]=="trace":
            for bits in (4,5):
                trace(v,bits)
        save(v,"windows",[r for bits in (4,5) for r in export(v,bits)])
    check(v)
