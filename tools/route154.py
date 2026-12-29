"""Reconcile v152's seven-grid prediction with measured full-window work and exposed time."""
from collections import Counter
import sys

from isa154 import save
from opening58 import B, read
import route_cost
from session154 import BASE
from window152 import proposed


def measured(version,comparison=154):
    assert (comparison,version) in ((154,147),(154,154),(162,161),(162,162))
    source = "v162-control.csv" if version==161 else f"v{version}-stages.csv"
    rows = read(B/source)
    route_cost.verify(rows,version,mixed=True)
    data = iter(rows)
    for sweep,sizes in proposed(True,version==comparison):
        batches = [n for n in sizes if n>1]
        order = [(l,n) for l in range(2,14) for n in batches]
        order += [(l,n) for n in batches for l in range(14,40)]
        for layer,size in order:
            r = next(data)
            assert int(r["start_token"])==256*sweep["start"] and int(r["chunks"])==size
            assert int(r["gate"])==(4 if layer<24 else 5) and int(r["down"])==(5 if layer<16 else 6)
    assert next(data,None) is None
    assert sum(int(r["chunks"]) for r in rows)==750*38
    total = Counter()
    for r in rows:
        total.update({k[:-3]:int(x) for k,x in r.items() if k.endswith("_ns")})
    assert sum(total[k] for k in route_cost.STAGES)+total["gap"]-total["overlap"]==total["span"]
    timeline = read(B/f"v{comparison}-timeline.csv")
    families = ("route_lists","gate_panel","down","single_lists","single_gate","single_down")
    total["exclusive"] = sum(int(r["wall_ns"]) for r in timeline
                             if int(r["version"])==version and r["family"] in families)
    return total


def check():
    assert read(B/"v147-checks.csv")[1:]==read(B/"v154-checks.csv")[1:]
    a,b = map(measured,(147,154))
    predicted = read(B/"v152-cost.csv")
    for r in predicted:
        assert int(r["measured_ns"])==a[r["stage"]]
    for t in (a,b):
        t["seven"] = sum(t[r["stage"]] for r in predicted)
    print("Seven-grid prediction, s",sum(int(r["saved_ns"]) for r in predicted)/1e9)
    print("Stage seconds, v147 v154 saved. Exclusive includes singles.")
    for k in (*route_cost.STAGES,"gap","overlap","seven","span","exclusive"):
        print(k,*(round(x/1e9,6) for x in (a[k],b[k],a[k]-b[k])))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export needs the v154 Systems trace.")
    if sys.argv[1:]:
        save("stages",list(route_cost.capture(BASE,154,mixed=True)))
    check()
