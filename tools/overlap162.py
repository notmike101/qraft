"""Locate exposed PCIe time across both eight versus ten comparisons."""
import sys

from opening58 import B, read
import overlap76
import session154
import session162

CAPTURES = {**session154.VERSIONS,**session162.VERSIONS}
TABLE = "v162-overlap.csv"


def check():
    overlap76.check(CAPTURES,TABLE)
    rows = read(B/TABLE)
    for prior,current in (session154.VERSIONS,session162.VERSIONS):
        def arm(v):
            return [r for r in rows if int(r["version"])==v]
        def total(group,k):
            return sum(int(r[k]) for r in group)
        a,b = arm(prior),arm(current)
        assert len(a)==len(b)==48
        assert total(a,"payload")==total(b,"payload")
        print(prior,current,"first 79,872 positions / remaining 112,384 full-chunk positions")
        for k in ("elapsed_ns","exposed_ns","capture_ns","instantiate_ns","launch_ns","copy_ns"):
            print(k,"ms saved",*(round((total(a[i:j],k)-total(b[i:j],k))/1e6,4) for i,j in ((0,16),(16,48))))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Use assertions. Export requires all four local Systems profiles.")
    if sys.argv[1:]:
        session162.save("overlap",list(overlap76.export(CAPTURES)))
    check()
