"""Time from index scoring to the first attention consumer on real prefill chunks."""
from collections import Counter
from contextlib import closing
import sqlite3
import sys

from opening58 import B, read
from session103 import VERSIONS, save


def joined(v,db,start,end,token):
    wanted = Counter(("indexPanel","parallelSelect","zipPositions","zippedPrompt","staticPrompt",
                      "staticPrompt","rope","attendTile"))
    group = []
    count = 0
    for key,a,b,x,y,z in db.execute("""
        SELECT s.value,k.start,k.end,k.gridX,k.gridY,k.gridZ
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
        WHERE k.start>=? AND k.end<=? ORDER BY k.start
    """,(start,end)):
        if not group and key!="indexPanel":
            continue
        group.append((key,a,b))
        if key=="zippedPrompt":
            assert (x,y,z)==(4,16,128)
        if key!="attendTile":
            continue
        assert Counter(k for k,_,_ in group)==wanted
        assert (x,y,z)==(33,4,256)
        score, = [(l,r) for k,l,r in group if k=="indexPanel"]
        sel, = [(l,r) for k,l,r in group if k=="parallelSelect"]
        q, = [(l,r) for k,l,r in group if k=="zippedPrompt"]
        # Time to the first consumer's start counts bubbles and contention.
        # Up to sub-microsecond apparent intersections occur on the serial stream.
        assert max(r for _,_,r in group[:-1])-a<1000
        overlap = max(0,min(sel[1],q[1])-max(sel[0],q[0]))
        yield dict(version=v,start_token=token,ordinal=count,score_ns=score[1]-score[0],
                   select_ns=sel[1]-sel[0],query_ns=q[1]-q[0],query_overlap_ns=overlap,
                   joined_ns=a-score[0])
        count += 1
        group = []
    assert not group


def collect():
    for v,base in VERSIONS.items():
        with closing(sqlite3.connect(base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)) as db:
            spans = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='prefill layer sweep' ORDER BY start")
            for (a,b),r in zip(spans,read(B/f"v{v}-sweeps.csv"),strict=True):
                assert b-a==int(r["span_ns"])
                yield from joined(v,db,a,b,int(r["start_token"]))


def check():
    data = iter(read(B/"v103-joined.csv"))
    for v in VERSIONS:
        total = Counter()
        for span in read(B/f"v{v}-sweeps.csv"):
            start = span["start_token"]
            product, = [r for r in read(B/f"v{v}-products.csv") if r["start_token"]==start and
                        (r["inputs"],r["outputs"])==("2048","8192")]
            counts = Counter()
            for i in range(int(product["calls"])):
                row = {k:int(x) for k,x in next(data).items()}
                assert (row.pop("version"),row.pop("start_token"),row.pop("ordinal"))==(v,int(start),i)
                assert 0<=row["query_overlap_ns"]<=min(row["select_ns"],row["query_ns"])
                assert row["joined_ns"]>max(row["score_ns"],row["select_ns"],row["query_ns"])
                counts.update(row)
                counts["concurrent"]+=int(row["query_overlap_ns"]>=1000)
            assert counts["query_ns"]==int(product["elapsed_ns"])
            for kernel,metric in (("parallelSelect","select_ns"),("indexPanel","score_ns")):
                shape, = [r for r in read(B/f"v{v}-shapes.csv") if r["start_token"]==start and r["kernel"]==kernel]
                assert counts[metric]==int(shape["elapsed_ns"]) and shape["calls"]==product["calls"]
            total.update(counts)
            print(v,start,"joined",round(counts["joined_ns"]/1e9,5),"concurrent",counts["concurrent"])
        print(v,{k:round(x/1e9,6) if k.endswith("_ns") else x for k,x in total.items()})
    assert next(data,None) is None


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("joined",list(collect()))
    else:
        assert len(sys.argv)==1
    check()
