"""Compare actual ten/eight-window execution under identical streaming verification."""
import sys

from opening58 import B, read
import route_cost
from route154 import measured
from session162 import VERSIONS, save


def check():
    assert read(B/"v161-checks.csv")==read(B/"v162-checks.csv")
    predicted = read(B/"v152-cost.csv")
    both = []
    for version in VERSIONS:
        total = measured(version,comparison=162)
        total["seven"] = sum(total[r["stage"]] for r in predicted)
        sweeps = read(B/f"v{version}-sweeps.csv")
        for key in ("h2d_ns","h2d_outside_ns","span_ns"):
            total[key] = sum(int(r[key]) for r in sweeps)
        both.append(total)
    a,b = both
    print("Seconds, v161 v162 saved. Exclusive includes singles. Sweep and copy spans overlap.")
    for k in (*route_cost.STAGES,"gap","overlap","seven","span","exclusive","h2d_ns","h2d_outside_ns","span_ns"):
        print(k,*(round(x/1e9,6) for x in (a[k],b[k],a[k]-b[k])))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export needs both Systems captures.")
    if sys.argv[1:]:
        for version,base in VERSIONS.items():
            save("control" if version==161 else "stages",list(route_cost.capture(base,version,mixed=True)))
    check()
