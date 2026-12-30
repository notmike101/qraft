"""Measure the v226 Q8 projection in an actual fixed reply using Nsight Systems."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

sys.path.insert(0,"tools")
from dynamic225 import ARGS
from session59 import idle, NSYS

base = Path("profiles/v228-head")
exe = Path("build/dynamic226/spec150.exe")
args = [*ARGS,"--profile","--profile-reply","1","--runs","2"]


def capture():
    ref = json.loads(Path("results/q226-mapped-b/identity.json").read_text())
    assert ref["sha256"]==hashlib.sha256(exe.read_bytes()).hexdigest()
    assert not list(base.parent.glob(base.name+".*"))
    idle()
    os.environ["QRAFT_PLE_MODE"] = "mapped"
    with base.with_suffix(".log").open("xb") as log:
        subprocess.run([NSYS,"profile","--sample=none","--cpuctxsw=none","--cuda-graph-trace=node",
                        "--capture-range=cudaProfilerApi","--capture-range-end=stop",
                        "--cuda-flush-interval=50","-t","cuda,nvtx","-o",base,
                        sys.executable,__file__,"child"],stdout=log,stderr=subprocess.STDOUT,
                       stdin=subprocess.DEVNULL,check=True)
        subprocess.run([NSYS,"export","--type","sqlite","-o",base.with_suffix(".sqlite"),
                        base.with_suffix(".nsys-rep")],stdout=log,stderr=subprocess.STDOUT,check=True)


def analyze():
    def lines(p,key):
        return [s for s in p.read_text().splitlines() if s.startswith(key)]
    for key,n in (("prompt_ids ",1),("generated_ids ",2)):
        entries = lines(base.with_suffix(".err"),key)
        assert len(entries)==n and entries==lines(Path("results/q226-mapped-b/log.txt"),key)[:n]
    widths = list(map(int,lines(base.with_suffix(".err"),"widths_123468 ")[1].split()[1:]))
    with sqlite3.connect("file:"+base.as_posix()+".sqlite?mode=ro",uri=True) as db:
        names = dict(db.execute("SELECT id,value FROM StringIds"))
        rows = list(db.execute("""SELECT start,end,streamId,demangledName,gridX,gridY,gridZ,blockX
                                  FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"""))
    end = rows[0][0]
    busy = 0
    heads = []
    for a,b,stream,k,x,y,z,threads in rows:
        busy += max(0,b-max(a,end))
        end = max(b,end)
        if "packedMatrix<" in names[k] and x in (62080,15520):
            heads.append(dict(start_ns=a-rows[0][0],ns=b-a,stream=stream,x=x,y=y,z=z,block=threads,kernel=names[k]))
    print("kernel_span_ns",end-rows[0][0],"union_ns",busy,"head_ns",sum(r["ns"] for r in heads),
          "count",len(heads),"widths",widths)
    assert len(heads)==sum(widths)
    with open("benchmarks/v228-head.csv","x",newline="") as f:
        w = csv.DictWriter(f,fieldnames=heads[0],lineterminator="\n")
        w.writeheader()
        w.writerows(heads)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    if sys.argv[1:]==["child"]:
        with base.with_suffix(".out").open("xb") as out,base.with_suffix(".err").open("xb") as err:
            subprocess.run([exe,*args],stdout=out,stderr=err,input=b"",check=True)
    elif sys.argv[1:]==["capture"]:
        capture()
    else:
        analyze()
