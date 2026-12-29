"""Attribute tool-response ingestion separately from speculative verification."""
from contextlib import closing
import re
import sqlite3
import sys

from opening58 import B, read
from session89 import BASE
from stage91 import save
from timeline71 import FIELDS, partition

RUNS = ("agent89-cache-norm89","agent89-cache-norm89b")


def classify(symbol):
    name = re.search(r"\b(\w+)(?:<|\()",symbol)[1]
    assert name not in ("copy","h2d","no_kernel","concurrent_kernels")
    return name


def activity():
    uri = BASE.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        ranges = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='known input' ORDER BY start"))
        waits = [r for r in read(B/"v89-waits.csv") if r["label"]==RUNS[0]]
        assert len(ranges)==len(waits)==3
        for (start,end),wait in zip(ranges,waits,strict=True):
            # Only complete width-eight rows have this label. Exclude the
            # short final target, the first draw and all speculative calls.
            assert not db.execute("""SELECT count(*) FROM NVTX_EVENTS WHERE text='target verify'
                        AND start<? AND end>?""",(end,start)).fetchone()[0]
            assert not db.execute("""SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL
                        WHERE start<? AND end>? AND (start<? OR end>?)""",(end,start,start,end)).fetchone()[0]
            totals = partition(db,start,end,classify)
            h2d,volume = db.execute("""SELECT count(*),sum(bytes) FROM CUPTI_ACTIVITY_KIND_MEMCPY
                               WHERE start>=? AND end<=? AND copyKind=1""",(start,end)).fetchone()
            for name,counts in sorted(totals.items()):
                yield dict(turn=wait["turn"],rows=wait["known_rows"],span_ns=end-start,
                           h2d_calls=h2d,h2d_bytes=volume,kernel=name,**{k:counts[k] for k in FIELDS})


def widths(version):
    if version==57:
        rounds = read(B/"v57-session-widths.csv")
        labels_by_case = {"fixed":("v4-v57-live-packed-a","v4-v57-live-packed-b"),"agent":("agent57-cache-packed",)}
        turns = [dict(r,label="v4-v57-live-packed-"+r["start"].lower())
                 for r in read(B/"coding150k.csv") if r["build"]=="v57"]
        turns += [dict(r,label=r["session"],eos=int(r["eos"]=="True")) for r in read(B/"sessions.csv")
                  if r["session"] in labels_by_case["agent"]]
    else:
        assert version==89
        rounds = read(B/"v89-rounds.csv")
        turns = read(B/"v89-trials.csv")
        labels_by_case = {"fixed":("v89-norm89","v89-norm89b"),"agent":RUNS}
    for case,labels in labels_by_case.items():
        data = [r for r in rounds if r["label"] in labels]
        trials = [r for r in turns if r["label"] in labels]
        assert len(trials)==len(labels)*(6 if case=="fixed" else 4)
        assert all(int(r["visible"])-1==int(r["rounds"])+int(r["accepted"])-int(r["eos"]) for r in trials)
        total = sum(int(r["rounds"]) for r in data)
        assert total==sum(int(r["rounds"]) for r in trials)
        assert sum(int(r["accepted"]) for r in data)==sum(int(r["accepted"]) for r in trials)
        intervals = sum(int(r["visible"])-1 for r in trials)
        for width in (1,2,3,4,6,8):
            subset = [r for r in data if int(r["width"])==width]
            count = sum(int(r["rounds"]) for r in subset)
            accepted = sum(int(r["accepted"]) for r in subset)
            assert count>0 and 0<=accepted<=count*(width-1)
            yield dict(version=version,case=case,width=width,rounds=count,accepted=accepted,
                       intervals_per_round=intervals/total,
                       share=count/total,positions=1+accepted/count,
                       verify_ms=sum(float(r["verify_ms"]) for r in subset)/count,
                       round_ms=sum(float(r["total_ms"]) for r in subset)/count)


def decompose(version):
    # Accounting identity, not the result of changing verification width.
    # Confidence, history and the draft distribution differ across groups.
    rows = list(widths(version))
    archived = [r for r in read(B/"v91-widths.csv") if int(r["version"])==version]
    assert [{k:str(v) for k,v in r.items()} for r in rows]==archived
    print(version,"intervals/round",rows[0]["intervals_per_round"],rows[6]["intervals_per_round"])
    pairs = list(zip(rows[:6],rows[6:],strict=True))
    assert all(a["width"]==b["width"] for a,b in pairs)
    for k in ("positions","verify_ms","round_ms"):
        fixed,agent = [sum(r["share"]*r[k] for r in group) for group in zip(*pairs)]
        mix = sum((a["share"]-b["share"])*(a[k]+b[k])/2 for a,b in pairs)
        within = sum((a[k]-b[k])*(a["share"]+b["share"])/2 for a,b in pairs)
        assert abs(fixed-agent-mix-within)<1e-9
        print(k,"fixed agent difference mix within",fixed,agent,fixed-agent,mix,within)
    if version==57:
        return
    narrow = sum(r["round_ms"]*r["rounds"] for r in rows[6:] if r["width"]<=2)/2
    stream = sum(float(r["last_ms"])-float(r["ttft_ms"]) for r in read(B/"v89-trials.csv")
                 if r["label"] in RUNS)/2
    print("narrow ms",narrow,"stream ms",stream,"required fraction",(stream-4511*1000/300)/narrow)


def check():
    decompose(57)
    decompose(89)
    rows = read(B/"v91-known.csv")
    waits = read(B/"v89-waits.csv")
    assert {r["turn"] for r in rows}=={"1","2","3"}
    for turn,count in enumerate((600,744,744),1):
        group = [r for r in rows if int(r["turn"])==turn]
        by = {r["kernel"]:r for r in group}
        assert len(by)==len(group)
        span = int(group[0]["span_ns"])
        assert sum(int(r["wall_ns"]) for r in group)==span
        for r in group:
            assert int(r["rows"])==count and int(r["span_ns"])==span
            assert int(r["h2d_calls"])==count//8 and int(r["h2d_bytes"])==count*2308
            assert all(int(r[k])>=0 for k in FIELDS)
            assert int(r["wall_ns"])==int(r["alone_ns"])+int(r["with_copy_ns"])
            assert int(r["with_h2d_ns"])<=int(r["with_copy_ns"])
            if r["kernel"] not in ("concurrent_kernels","no_kernel"):
                assert int(r["wall_ns"])<=int(r["summed_ns"])
        for key in ("copyPlanes","tiledGate","coldGate","panelDown","jointPanel"):
            assert int(by[key]["calls"])==count//8*40
        print("turn",turn,count,"rows",round(span/1e6,3),"ms")
    for key in ("copyPlanes","coldGate","tiledGate","panelDown","jointPanel","laneHC","fill",
                "no_kernel","concurrent_kernels"):
        print(key,*(round(sum(int(r[k]) for r in rows if r["kernel"]==key)/1e6,3)
                    for k in ("summed_ns","wall_ns")))
    data = read(B/"v89-trials.csv")
    for label in RUNS:
        follow = [r for r in data if r["label"]==label and int(r["cached"])]
        stage = [r for r in waits if r["label"]==label]
        assert len(follow)==len(stage)==3
        for w,r in zip(stage,follow,strict=True):
            assert int(w["evaluated"])==int(r["evaluated"])
            assert int(w["known_rows"])==(int(r["evaluated"])-1)//8*8
            assert abs(float(r["ttft_ms"])-float(w["ttft_ms"]))<.001
        known = sum(float(w["known_ms"]) for w in stage)
        first = sum(float(r["ttft_ms"]) for r in follow)
        end = sum(float(r["last_ms"]) for r in follow)
        n = sum(int(r["visible"]) for r in follow)
        print(label,"known/TTFT/follow-up ms",known,first,end,"visible",n,
              "rate",n*1000/end,"ceiling with free bulk",n*1000/(end-known),
              "ceiling with zero TTFT",n*1000/(end-first))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("known",list(activity()))
        save("widths",[*widths(57),*widths(89)])
    else:
        assert len(sys.argv)==1
    check()
