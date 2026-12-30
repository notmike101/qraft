"""Check the early-window bias using equal GPU wall-time slices of the opening."""
from collections import Counter
import csv
from pathlib import Path
import sqlite3
from storage226 import save


def split(db):
    names=dict(db.execute("select id,value from StringIds"))
    tables={r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    first,last=db.execute("select min(start),max(end) from CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
    sql="select start,end,demangledName from CUPTI_ACTIVITY_KIND_KERNEL"
    for kind in ("MEMSET","MEMCPY"):
        table="CUPTI_ACTIVITY_KIND_"+kind
        if table in tables:
            sql+=f" union all select start,end,NULL from {table}"
            a,b=db.execute(f"select min(start),max(end) from {table}").fetchone()
            if a is not None:
                first,last=min(first,a),max(last,b)
    bounds=[first+(last-first)*i//10 for i in range(11)]
    rows=[]
    for i,(a,b) in enumerate(zip(bounds,bounds[1:])):
        # Disjoint half-open intervals. Count duration in each intersected
        # slice, including kernels straddling a boundary. Ignore zero lengths.
        edges=[]
        for s,e,name in db.execute("select * from ("+sql+") where end>? and start<?",(a,b)):
            if s>=e:
                continue
            symbol=names.get(name,"").split("<",1)[0]
            family={"void dense_six::project":"q6_scalar","void dense_six::verify":"q6_panel",
                    "void copyPlanes":"upload","void coldGate":"cold_gate",
                    "void tiledGate":"gate","void singleGate":"gate",
                    "void panelDown":"down","void teamDown":"down",
                    "void proposal::draftTile":"draft"}.get(symbol,"other")
            edges.append((max(s,a),1,family))
            edges.append((min(e,b),-1,family))
        active=Counter()
        alone=Counter()
        count=0
        busy=0
        prev=a
        for t,d,k in sorted(edges):
            if count>0:
                busy+=t-prev
                if count==1:
                    alone[next(iter(active))]+=t-prev
            count+=d
            active[k]+=d
            if active[k]==0:
                del active[k]
            prev=t
        assert count==0 and not active and sum(alone.values())<=busy<=b-a
        rows.append(dict(decile=i+1,span_ns=b-a,busy_ns=busy,
                         **{k+"_alone_ns":alone[k] for k in
                            ("upload","cold_gate","q6_scalar","q6_panel","gate","down","draft","other")}))
    return rows


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    with sqlite3.connect("file:profiles/v242-opening-b.sqlite?mode=ro",uri=True) as db:
        rows=split(db)
    prefix=Path("benchmarks/v242-opening-span.csv")
    with prefix.open() as f:
        total,=csv.DictReader(f)
    assert sum(r["span_ns"] for r in rows)==int(total["span_ns"])
    assert sum(r["busy_ns"] for r in rows)==int(total["union_ns"])
    assert sum(v for r in rows for k,v in r.items() if k.endswith("_alone_ns"))==int(total["alone_ns"])
    save("benchmarks/v242-slices.csv",rows)
    print("upload + coldGate alone (ms)",[round((r["upload_alone_ns"]+r["cold_gate_alone_ns"])/1e6,2) for r in rows])
