"""Compare idle gaps in the recorded CUDA work with clock event samples."""
from contextlib import closing
from itertools import groupby
from pathlib import Path
import sqlite3
import sys

from opening58 import B, read
from session68 import save


def uploads():
    for v in (66,67,68):
        uri=Path(f"profiles/v{v}-session.sqlite").resolve().as_uri()+"?mode=ro"
        with closing(sqlite3.connect(uri,uri=True)) as db:
            stop=db.execute("SELECT start FROM NVTX_EVENTS WHERE text='draft park'").fetchone()[0]
            pin=db.execute("""SELECT end FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
                WHERE s.value LIKE 'cudaHostAlloc%' AND start<? ORDER BY end-start DESC LIMIT 1""",(stop,)).fetchone()[0]
            data=list(db.execute("""SELECT r.start,r.end,m.start,m.end,m.bytes FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                JOIN CUPTI_ACTIVITY_KIND_MEMCPY m ON r.correlationId=m.correlationId
                JOIN StringIds s ON s.id=r.nameId WHERE r.start>=? AND r.end<=? AND s.value LIKE 'cudaMemcpyAsync%'
                AND m.copykind=1 AND m.bytes>=100000000 ORDER BY r.start""",(pin,stop)))
            assert len(data)==81
            for i,(a,b,c,d,n) in enumerate(data):
                yield dict(version=v,index=i,call_ns=a-pin,return_ns=b-pin,start_ns=c-pin,end_ns=d-pin,size=n)


def spans(db):
    windows=list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='prefill layer sweep' ORDER BY start"))
    for i,(a,b) in enumerate(windows):
        yield "prefill",i,a,b
    verify=list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='target verify' ORDER BY start"))
    steps=read(B/"v68-targets.csv")
    assert len(verify)==len(steps)==2429
    for turn,items in groupby(zip(steps,verify),key=lambda pair:pair[0]["turn"]):
        times=[span for _,span in items]
        yield "review",int(turn),times[0][0],times[-1][1]


def intervals():
    uri=Path("profiles/v68-session.sqlite").resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        tables=[x[0] for x in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        names=["CUPTI_ACTIVITY_KIND_"+kind for kind in ("KERNEL","MEMCPY","MEMSET")
               if "CUPTI_ACTIVITY_KIND_"+kind in tables]
        assert len(names)>=2
        # Instrumented CUDA activity only. This cannot see unrelated display work.
        sql=" UNION ALL ".join("SELECT start,end FROM "+table+" WHERE start<? AND end>?" for table in names)
        for phase,index,a,b in spans(db):
            gaps=[]
            count=0
            cursor=a
            for x,y in db.execute(sql+" ORDER BY start",(b,a)*len(names)):
                x,y=max(a,x),min(y,b)
                if not count:
                    first=x
                elif x>cursor:
                    gaps.append(x-cursor)
                cursor=max(cursor,y)
                count+=1
            assert count and gaps and cursor<=b
            gaps.sort()
            yield dict(phase=phase,index=index,calls=count,ns=cursor-first,leading_ns=first-a,trailing_ns=b-cursor,
                       gaps=len(gaps),gap_ns=sum(gaps),p50_ns=gaps[len(gaps)//2],
                       p99_ns=gaps[len(gaps)*99//100],max_ns=gaps[-1],
                       ge100us=sum(x>=100000 for x in gaps),ge1ms=sum(x>=1000000 for x in gaps),
                       ge10ms=sum(x>=10000000 for x in gaps))


def check():
    stages=read(B/"v68-setup.csv")
    copies=read(B/"v68-uploads.csv")
    for stage in stages:
        v=stage["version"]
        r=[entry for entry in copies if entry["version"]==v]
        assert len(r)==int(stage["copies"])==81
        assert sum(int(x["size"]) for x in r)==int(stage["upload_bytes"])
        assert r[0]["start_ns"]==stage["upload_start_ns"] and r[-1]["end_ns"]==stage["upload_end_ns"]
        assert sum(int(x["end_ns"])-int(x["start_ns"]) for x in r)==int(stage["upload_ns"])
        assert all(0<int(x["call_ns"])<=int(x["return_ns"]) and
                   int(x["call_ns"])<=int(x["start_ns"])<int(x["end_ns"]) for x in r)
        print(v,"first call and start ms",int(r[0]["call_ns"])/1e6,int(r[0]["start_ns"])/1e6)
    data=read(B/"v68-gaps.csv")
    assert len(data)==8
    for phase in ("prefill","review"):
        selected=[x for x in data if x["phase"]==phase]
        assert [int(x["index"]) for x in selected]==list(range(4))
        for x in selected:
            assert 0<int(x["gaps"])<int(x["calls"])
            assert 0<int(x["p50_ns"])<=int(x["p99_ns"])<=int(x["max_ns"])<=int(x["gap_ns"])<int(x["ns"])
            assert 0<=int(x["ge10ms"])<=int(x["ge1ms"])<=int(x["ge100us"])<=int(x["gaps"])
        total=lambda key:sum(int(x[key]) for x in selected)
        print(phase,"gap s",round(total("gap_ns")/1e9,4),"of",round(total("ns")/1e9,4),
              "max ms",max(int(x["max_ns"]) for x in selected)/1e6,
              ">=1 and >=10 ms",total("ge1ms"),total("ge10ms"))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("enable assertions")
    if sys.argv[1:]:
        save("uploads",list(uploads()))
        save("gaps",list(intervals()))
    check()
