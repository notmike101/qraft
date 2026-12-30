"""Nsight Systems captures of real Q5_K_M requests. No speed claims from profiles."""
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

from qualification237 import M
from session59 import NSYS, idle
from storage226 import save

model = Path("build/q5m236/spec150.exe")
PANEL = "22a306ee1142e42f06fbaf7c6e91e2081474021e129a57d16acf98c8a116d274"


def capture(case, base, source, args):
    assert sha256(model.read_bytes()).hexdigest()==source["sha256"]==(PANEL if case=="opening" else M)
    assert not list(base.parent.glob(base.name+".*"))
    assert os.environ.get("QRAFT_DYNAMIC35_ROOT"),"set QRAFT_DYNAMIC35_ROOT to the pinned model directory"
    idle()
    os.environ.update(QRAFT_PLE_MODE="mapped",QRAFT_Q8_PANEL_HEAD="1")
    if case=="opening":
        os.environ["QRAFT_Q6_PANEL"]="1"
    with base.with_suffix(".log").open("xb") as log:
        subprocess.run([NSYS,"profile","--sample=none","--cpuctxsw=none","--cuda-graph-trace=node",
                        "--capture-range=cudaProfilerApi","--capture-range-end=stop",
                        "--cuda-flush-interval=50","-t","cuda,nvtx","-o",base,
                        sys.executable,__file__,case,"child"],stdout=log,stderr=subprocess.STDOUT,
                       stdin=subprocess.DEVNULL,check=True)
        subprocess.run([NSYS,"export","--type","sqlite","-o",base.with_suffix(".sqlite"),
                        base.with_suffix(".nsys-rep")],stdout=log,stderr=subprocess.STDOUT,check=True)


def summary(base,folder,case,count=None):
    def lines(file,key):
        return [s for s in file.read_text().splitlines() if s.startswith(key)]
    if count is None:
        count=2 if case=="fixed" else 1
    output=base.with_suffix(".out").read_bytes().replace(b"\r\n",b"\n")
    assert output and (folder/"out.txt").read_bytes().replace(b"\r\n",b"\n").startswith(output)
    for key in ("generated_ids ","cached="):
        events=lines(base.with_suffix(".err"),key)
        assert len(events)==count and events==lines(folder/"log.txt",key)[:count],key
    if case=="fixed":
        assert lines(base.with_suffix(".err"),"prompt_ids ")==lines(folder/"log.txt","prompt_ids ")
    with sqlite3.connect("file:"+base.as_posix()+".sqlite?mode=ro",uri=True) as db:
        names=dict(db.execute("SELECT id,value FROM StringIds"))
        tables={s for s, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        intervals=[]
        for a,b,s,k,x,y,z,block in db.execute(
                "SELECT start,end,streamId,demangledName,gridX,gridY,gridZ,blockX FROM CUPTI_ACTIVITY_KIND_KERNEL"):
            intervals.append((a,b,(names[k],x,y,z,block,s)))
        for table in ("MEMCPY","MEMSET"):
            if "CUPTI_ACTIVITY_KIND_"+table in tables:
                for a,b,s in db.execute("SELECT start,end,streamId FROM CUPTI_ACTIVITY_KIND_"+table):
                    intervals.append((a,b,(table,0,0,0,0,s)))
    edges=[]
    totals=defaultdict(lambda:[0,0,0])
    for i,(a,b,key) in enumerate(intervals):
        assert b>=a
        if b==a: continue
        totals[key][0]+=1
        totals[key][1]+=b-a
        edges.extend([(a,1,i),(b,-1,i)])
    edges.sort()
    live=set()
    prev=edges[0][0]
    busy=0
    for t,sign,i in edges:
        if live:
            busy+=t-prev
            if len(live)==1:
                totals[intervals[next(iter(live))][2]][2]+=t-prev
        if sign==1: live.add(i)
        else: live.remove(i)
        prev=t
    span=prev-edges[0][0]
    assert not live and 0<busy<=span
    rows=[dict(kernel=k,grid_x=x,grid_y=y,grid_z=z,threads=block,stream=s,calls=n,
               sum_ns=ns,alone_ns=exclusive)
          for (k,x,y,z,block,s),(n,ns,exclusive) in totals.items()]
    rows.sort(key=lambda r:-r["alone_ns"])
    assert any("dense_six::project" in r["kernel"] for r in rows)
    if case=="opening":
        assert lines(base.with_suffix(".err"),"profile_reply=")==["profile_reply=0 rounds=845"]
        assert sum(r["calls"] for r in rows if "dense_six::verify" in r["kernel"])==30*(845-309)
        assert sum(r["calls"] for r in rows if "dense_six::project" in r["kernel"])==30*309
    prefix="benchmarks/v242-opening" if case=="opening" else "benchmarks/"+base.name
    save(prefix+".csv",rows)
    save(prefix+"-span.csv",[dict(case=case,span_ns=span,union_ns=busy,
         alone_ns=sum(r["alone_ns"] for r in rows),activities=sum(r["calls"] for r in rows),
         ids_sha256=sha256("\n".join(lines(base.with_suffix(".err"),"generated_ids ")).encode()).hexdigest())])
    print(case,len(intervals),span,busy)
    for row in rows[:8]:
        print(row["kernel"][:68],row["calls"],row["alone_ns"])


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=3 or sys.argv[1] not in ("fixed","cache","opening"):
        raise SystemExit("profile238.py fixed|cache|opening capture|report")
    case,action=sys.argv[1:]
    folder=Path("results")/f"q237-{case}-a"
    base=Path("profiles")/f"v238-{case}"
    if case=="opening":
        model=Path("build/q5m240/spec150.exe")
        folder=Path("results/panel240-cache-a")
        base=Path("profiles/v242-opening-b")
    source=json.loads((folder/"identity.json").read_text())
    args=source["args"][1:]
    if case=="fixed":
        args+=["--profile","--profile-reply","1","--runs","2"]
    else:
        args[args.index("--runs")+1]="1"
        args+=["--profile"]
        if case=="opening":
            args+=["--profile-reply","0"]
    if action=="capture":
        capture(case,base,source,args)
    elif action=="child":
        with base.with_suffix(".out").open("xb") as out,base.with_suffix(".err").open("xb") as err:
            subprocess.run([model,*args],stdout=out,stderr=err,input=b"",check=True)
    elif action=="report":
        summary(base,folder,case)
    else:
        raise ValueError(action)
