"""Join v126 demand with existing Systems rounds. Observational comparisons only."""
from statistics import mean, median
import sys

from intersect126 import table
from opening58 import B, read
from tiles94 import save
from width117 import VERSIONS

FIELDS = ("busy_ns","gate_ns","down_ns","copy_ns","gate_overlap_ns")


def compare():
    verified = [r for r in table("intersections") if r["phase"]=="verify"]
    sha = next(r["sha256"] for r in read(B/"v126-checks.csv") if r["item"]=="draws")
    assert len(verified)==2429
    for version in (*VERSIONS,121):
        assert sha==next(r["sha256"] for r in read(B/f"v{version}-checks.csv") if r["item"]=="draws")
        rows = []
        for i,(r,t) in enumerate(zip(verified,read(B/f"v{version}-targets.csv"),strict=True)):
            assert (i,r["turn"],r["width"])==tuple(int(t[k]) for k in ("step","turn","width"))
            assert 0<=int(t["gate_overlap_ns"])<=min(int(t["gate_ns"]),int(t["copy_ns"]))
            rows.append((r,t))
        for width in (1,2):
            full = [pair for pair in rows if pair[0]["width"]==width]
            for fills in (0,1,2):
                group = [pair for pair in full if min(pair[0]["fills"],2)==fills]
                yield describe(version,width,("none","one","multiple")[fills],group)
            if width==2:
                # Stable order breaks ties within a quartile boundary.
                hot = sorted((p for p in full if not p[0]["fills"]),key=lambda p:p[0]["distinct"])
                assert len(hot)==332
                for i in range(4):
                    yield describe(version,width,"warm_q"+str(i+1),hot[i*83:(i+1)*83])


def describe(version,width,group,pairs):
    return dict(version=version,width=width,group=group,rounds=len(pairs),
                distinct_per_layer=round(mean(r["distinct"] for r,t in pairs)/40,6),
                **{field:median(int(t[field]) for r,t in pairs) for field in FIELDS})


def check():
    rows = list(compare())
    assert [{k:str(v) for k,v in row.items()} for row in rows]==read(B/"v129-reuse.csv")
    for width in (1,2):
        for group in ("none","one","multiple","warm_q1","warm_q2","warm_q3","warm_q4"):
            part = [r for r in rows if (r["width"],r["group"])==(width,group)]
            if not part:
                continue
            assert len(part)==5 and len({(r["rounds"],r["distinct_per_layer"]) for r in part})==1
            print(width,group,part[0]["rounds"],round(part[0]["distinct_per_layer"],3),
                  *(round(median(r[field] for r in part)/1000,2) for field in FIELDS))
    for field in FIELDS:
        delta = [(b[field]-a[field])/1000 for a,b in zip(
            (r for r in rows if r["group"]=="warm_q1"),(r for r in rows if r["group"]=="warm_q4"),strict=True)]
        print(field,"q4 minus q1 us",*(round(t,3) for t in (min(delta),median(delta),max(delta))))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Optional: export from published tables.")
    if sys.argv[1:]:
        save(129,"reuse",list(compare()))
    check()
