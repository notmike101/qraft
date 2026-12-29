"""Check whether the two prefill changes save time in the same long session."""
from collections import Counter
import sys

from opening58 import B, read
from phase142 import SHAPES
from session143 import save


def breakdown(version):
    # Use the same v131 trace in each comparison. Compare the controls too
    # so that an updated classifier cannot silently change the reference.
    tables = {v:read(B/f"v{v}-timeline.csv") for v in (137,142,143)}
    controls = [[r for r in table if r["version"]=="131"] for table in tables.values()]
    assert controls[0]==controls[1]==controls[2]
    rows = controls[0] if version==131 else [r for r in tables[version] if int(r["version"])==version]
    spans = read(B/f"v{version}-sweeps.csv")
    products = read(B/f"v{version}-products.csv")
    checks = read(B/f"v{version}-checks.csv")
    assert checks[1:]==read(B/"v131-checks.csv")[1:]
    if version==143:
        assert checks==read(B/"v142-checks.csv")
    assert [int(r["start_token"]) for r in spans]==[0,79872,153600]
    for s in spans:
        token = s["start_token"]
        times = {r["family"]:int(r["wall_ns"]) for r in rows if r["start_token"]==token}
        assert sum(times.values())==int(s["span_ns"])
        large = 0
        for n,m,freq in SHAPES:
            entry, = (r for r in products if r["start_token"]==token and
                      (int(r["inputs"]),int(r["outputs"]))==(n,m))
            assert int(entry["calls"])==freq*int(s["chunks"])
            large += int(entry["elapsed_ns"])
        groups = {k:times.pop(k) for k in ("q8","attention","select","gate_panel","down","no_kernel")}
        assert times["concurrent_kernels"]>=0
        assert 0<int(s["h2d_outside_ns"])<=groups["no_kernel"]
        yield dict(version=version,start_token=token,span=int(s["span_ns"]),**groups,
                   other=sum(times.values()),large_summed=large,h2d_outside=int(s["h2d_outside_ns"]))


def report():
    data = []
    totals = {}
    for v in (131,137,142,143):
        rows = list(breakdown(v))
        data.extend(rows)
        total = Counter()
        for row in rows:
            total.update({k:x for k,x in row.items() if k not in ("version","start_token")})
        totals[v] = total
    print("Seconds by trace. Last two rows overlap earlier intervals.")
    print("interval v131 v137 v142 v143 saved_143")
    for key in totals[131]:
        values = [r[key] for r in totals.values()]
        print(key,*(round(t/1e9,5) for t in (*values,values[0]-values[-1])))
    for v in (137,142,143):
        t = totals[v]
        deltas = {k:totals[131][k]-t[k] for k in t}
        inside = sum(deltas[k] for k in ("q8","attention","select"))
        print(v,"Q8 + attention + selection savings, remaining savings (s)",
              round(inside/1e9,5), round((deltas["span"]-inside)/1e9,5))
    return data


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Optional export from the four archived CSV sets.")
    data = report()
    if sys.argv[1:]:
        save("joint",data)
    assert read(B/"v143-joint.csv")==[{k:str(value) for k,value in r.items()} for r in data]
