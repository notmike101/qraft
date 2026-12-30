"""Full production prompt capture on the frozen v240 build, one reply."""
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from hashlib import sha256

from profile238 import NSYS, idle, PANEL, save

model = Path("build/q5m240/spec150.exe")


def capture(base):
    assert not list(base.parent.glob(base.name+".*"))
    assert os.environ.get("QRAFT_DYNAMIC35_ROOT")
    assert sha256(model.read_bytes()).hexdigest()==PANEL
    idle()
    os.environ.update(QRAFT_Q6_PANEL="1",QRAFT_Q8_PANEL_HEAD="1",QRAFT_PLE_MODE="mapped")
    with base.with_suffix(".log").open("xb") as log:
        for cmd in ([NSYS,"profile","--sample=none","--cpuctxsw=none","--cuda-graph-trace=node",
                     "--cuda-flush-interval=100","-t","cuda,nvtx","-o",base,sys.executable,__file__,case,"child"],
                    [NSYS,"export","--type","sqlite","-o",base.with_suffix(".sqlite"),base.with_suffix(".nsys-rep")]):
            subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True)


def report(base,folder):
    from collections import defaultdict
    import heapq

    def lines(file,key):
        return [s for s in file.read_text().splitlines() if s.startswith(key)]
    err=base.with_suffix(".err")
    for key in ("generated_ids ","cached="):
        assert len(lines(err,key))==1 and lines(err,key)==lines(folder/"log.txt",key)[:1]
    out=base.with_suffix(".out").read_bytes().replace(b"\r\n",b"\n")
    assert out and (folder/"out.txt").read_bytes().replace(b"\r\n",b"\n").startswith(out)
    if case=="fixed":
        assert lines(err,"prompt_ids ")==lines(folder/"log.txt","prompt_ids ")
    assert lines(err,"panel_gdn_q6=")==["panel_gdn_q6=1"]
    tokens=int(lines(err,"cached=")[0].split("evaluated=")[1])
    assert tokens==(150000 if case=="fixed" else 192574)

    # The first sweep starts after draft park. Restore synchronizes the
    # prompt stream before the H2D copy. Include both transfers in this span.
    with sqlite3.connect("file:"+base.as_posix()+".sqlite?mode=ro",uri=True) as db:
        begin,end=db.execute("""select min(case when text='draft park' then start end),
            max(case when text='draft restore' then end end) from NVTX_EVENTS""").fetchone()
        assert 0<begin<end
        names=dict(db.execute("SELECT id,value FROM StringIds"))
        sql="""select start,end,demangledName,gridX,gridY,gridZ,blockX,streamId
               from CUPTI_ACTIVITY_KIND_KERNEL"""
        for i,k in enumerate(("MEMCPY","MEMSET"),1):
            names[-i]=k
            sql+=f" union all select start,end,{-i},0,0,0,0,streamId from CUPTI_ACTIVITY_KIND_{k}"
        query="select * from ("+sql+") where end>? and start<? order by start"
        totals=defaultdict(lambda:[0,0,0])
        live=[]
        busy=0
        prev=begin
        def advance(t):
            nonlocal prev,busy
            assert t>=prev
            if live:
                busy+=t-prev
                if len(live)==1:
                    totals[live[0][1]][2]+=t-prev
            prev=t
        for a,b,k,x,y,z,threads,s in db.execute(query,(begin,end)):
            a,b=max(a,begin),min(b,end)
            if a>=b:
                continue
            while live and live[0][0]<=a:
                advance(live[0][0])
                heapq.heappop(live)
            advance(a)
            key=(names[k],x,y,z,threads,s)
            totals[key][0]+=1
            totals[key][1]+=b-a
            heapq.heappush(live,(b,key))
        while live:
            advance(live[0][0])
            heapq.heappop(live)
    rows=[dict(kernel=k,grid_x=x,grid_y=y,grid_z=z,threads=threads,stream=s,calls=n,
               sum_ns=ns,alone_ns=exclusive)
          for (k,x,y,z,threads,s),(n,ns,exclusive) in totals.items()]
    rows.sort(key=lambda r:-r["alone_ns"])
    alone=sum(r["alone_ns"] for r in rows)
    assert 0<alone<=busy<=end-begin
    dense=[r for r in rows if "dense_six::project" in r["kernel"]]
    full=sum(r["calls"] for r in dense if r["grid_x"]==1536 and r["grid_y"]==16)
    chunks=sum(int(s.split("chunks=")[1].split()[0]) for s in lines(err,"future_sweep "))
    tail,=lines(err,"sweep_tail ")
    fields=dict(t.split("=") for t in tail.split()[1:])
    sizes=[int(fields[k]) for k in ("first","second") if int(fields[k])]
    assert sum(sizes)==int(fields["rows"]) and 256*chunks==int(fields["pos"])==tokens-sum(sizes)
    assert full==30*chunks and sum(r["calls"] for r in dense)==30*(chunks+len(sizes))
    prefix="benchmarks/"+base.name
    save(prefix+".csv",rows)
    save(prefix+"-span.csv",[dict(case=case,tokens=tokens,span_ns=end-begin,union_ns=busy,
        alone_ns=alone,activities=sum(r["calls"] for r in rows),dense_full_calls=full,
        dense_alone_ns=sum(r["alone_ns"] for r in dense),dense_sum_ns=sum(r["sum_ns"] for r in dense),
        ids_sha256=sha256(lines(err,"generated_ids ")[0].encode()).hexdigest())])
    print(case,full,end-begin,busy)
    for r in rows[:10]:
        print(r["kernel"][:52],r["grid_x"],r["grid_y"],r["calls"],round(r["alone_ns"]/1e9,4))


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=3 or sys.argv[1] not in ("fixed","cache"):
        raise SystemExit("prompt245.py fixed|cache capture|report")
    case,action=sys.argv[1:]
    folder=Path("results")/f"panel240-{case}-a"
    base=Path("profiles")/f"v245-{case}"
    source=json.loads((folder/"identity.json").read_text())
    assert source["sha256"]==PANEL and source["code"]==0
    args=source["args"][1:]
    if case=="fixed":
        args+=["--runs","1"]
    else:
        args[args.index("--runs")+1]="1"
    if action=="capture":
        capture(base)
    elif action=="child":
        with base.with_suffix(".out").open("xb") as out,base.with_suffix(".err").open("xb") as err:
            subprocess.run([model,*args],stdout=out,stderr=err,input=b"",check=True)
    elif action=="report":
        report(base,folder)
    else:
        raise ValueError(action)
