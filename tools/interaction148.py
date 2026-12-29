"""Compare the exposed compact attention work on six- and eight-chunk traces."""
from collections import Counter
import sys

from opening58 import B, read


def trace(report, version):
    return [r for r in read(B/f"v{report}-timeline.csv") if int(r["version"])==version]


def groups(report, version):
    rows = trace(report,version)
    scans = read(B/f"v{version}-sweeps.csv")
    assert sum(int(r["chunks"]) for r in scans)==751
    assert read(B/f"v{version}-checks.csv")[1:]==read(B/"v131-checks.csv")[1:]
    for scan in scans:
        token = int(scan["start_token"])
        part = [r for r in rows if int(r["start_token"])==token]
        times = {r["family"]:int(r["wall_ns"]) for r in part}
        assert len(part)==len(times) and sum(times.values())==int(scan["span_ns"])
        attention = times.pop("attention")
        selection = times.pop("select")
        routed = sum(times.pop(k) for k in ("gate_panel","down","route_lists","single_gate",
                                           "single_down","single_lists"))
        q8 = times.pop("q8")
        yield token,Counter(attention=attention,selection=selection,routed=routed,q8=q8,other=sum(times.values()))


def check():
    # Reclassification must not change how the same profile is billed.
    assert trace(137,131)==trace(147,131)
    assert trace(147,147)==trace(148,147)
    assert read(B/"v147-checks.csv")==read(B/"v148-checks.csv")
    for old,new in ((131,137),(147,148)):
        print(old,"to",new,"seconds saved. Attention, selection, routed, Q8, other, total")
        totals = Counter()
        for (start,a),(pos,b) in zip(groups(new,old),groups(new,new),strict=True):
            assert start==pos
            a.subtract(b)  # Retain regressions.
            print(start,*(round(n/1e9,5) for n in (*a.values(),sum(a.values()))))
            totals.update(a)
        affected = totals["attention"]+totals["selection"]
        print("all",*(round(n/1e9,5) for n in (*totals.values(),sum(totals.values()))))
        print("affected and remaining s",round(affected/1e9,5),round((sum(totals.values())-affected)/1e9,5))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:]:
        raise SystemExit("Enable assertions and run without arguments.")
    check()
