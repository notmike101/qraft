"""Audit signed projection timing on both six- and eight-chunk windows."""
from collections import Counter
import sys

from interaction148 import trace
from opening58 import B, read
from phase142 import SHAPES


def account(report, version):
    assert read(B/f"v{version}-checks.csv")[1:]==read(B/"v131-checks.csv")[1:]
    scans = read(B/f"v{version}-sweeps.csv")
    products = read(B/f"v{version}-products.csv")
    timeline = trace(report,version)
    start = 0
    assert len(scans)==3
    for scan in scans:
        chunks = int(scan["chunks"])
        assert start==int(scan["start_token"])
        part = [r for r in timeline if int(r["start_token"])==start]
        times = {r["family"]:int(r["wall_ns"]) for r in part}
        assert len(times)==len(part) and sum(times.values())==int(scan["span_ns"])
        large = {}
        for n,m,freq in SHAPES:
            row, = (r for r in products if int(r["start_token"])==start and
                    (int(r["inputs"]),int(r["outputs"]))==(n,m))
            assert int(row["calls"])==chunks*freq
            assert int(row["rows"])==chunks*freq*256
            assert int(row["products"])==int(row["rows"])*n*m
            large[f"{n}x{m}"] = int(row["elapsed_ns"])
        outside = int(scan["h2d_outside_ns"])
        assert 0<=outside<=times["no_kernel"]
        yield (start,chunks,int(scan["h2d_bytes"])),Counter(
            **large,large=sum(large.values()),q8_wall=times["q8"],
            h2d_outside=outside,span=sum(times.values()))
        start += chunks*256
    assert start==751*256


def check():
    assert trace(142,131)==trace(147,131)
    assert trace(148,147)==trace(149,147)
    assert read(B/"v147-checks.csv")==read(B/"v149-checks.csv")
    assert trace(162,161)==trace(169,161)
    assert read(B/"v161-checks.csv")==read(B/"v169-checks.csv")
    for old,new in ((131,142),(147,149),(161,169)):
        base,trial = Counter(),Counter()
        for (key,a),(other,b) in zip(account(new,old),account(new,new),strict=True):
            assert key==other
            base.update(a)
            trial.update(b)
        print(old,"to",new,"seconds (overlapping measures). Control, signed, saved")
        for k in base:
            print(k,*(f"{x/1e9:.6f}" for x in (base[k],trial[k],base[k]-trial[k])))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:]:
        raise SystemExit("Enable assertions and run without arguments.")
    check()
