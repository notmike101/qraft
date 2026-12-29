"""Audit all 12 expert kernels per full window on the same 751 review chunks."""
import sys

from isa147 import save
from opening58 import B, read
import route_cost
from session147 import BASE
from session131 import BASE as PRIOR


def down_coverage():
    """Price only the 32-route groups already produced by the eight-chunk gate."""
    assert read(B/"v143-checks.csv")[1:]==read(B/"v147-checks.csv")[1:]
    groups = read(B/"v145-groups.csv")
    stages = read(B/"v147-stages.csv")
    quads = residual = pairs = elapsed = 0
    for sweep in read(B/"v147-sweeps.csv"):
        start = sweep["start_token"]
        groups8 = [r for r in groups if r["wide"]=="1" and r["start"]==start and r["parts"]=="8"]
        windows = int(sweep["chunks"])//8
        assert [int(r["layer"]) for r in groups8]==list(range(2,40))
        assert all(int(r["windows"])==windows for r in groups8)
        # As in window145.layer_times, Q6_K starts at layer 16 in the resident suffix.
        active = [r for r in stages if r["start_token"]==start and r["chunks"]=="8" and r["down"]=="6"]
        assert len(active)==windows*24
        elapsed += sum(int(r["down16_ns"]) for r in active)
        for r in groups8:
            if int(r["layer"])>=16:
                quads += int(r["quads"])
                residual += int(r["pairs"])
                pairs += int(r["down_pairs"])
    assert 2*quads+residual==pairs
    print("Q6 down16 in eight-chunk windows, summed seconds",elapsed/1e9,
          "pairs, eligible quads, residual pairs",pairs,quads,residual,
          "eligible %",round(200*quads/pairs,3))


def check():
    down_coverage()
    for version,table in ((131,"control"),(147,"stages")):
        rows = read(B/f"v147-{table}.csv")
        route_cost.verify(rows,version,mixed=version==147)
        events = [r for r in read(B/"v147-timeline.csv") if int(r["version"])==version]
        def seconds(*groups):
            return sum(int(r["wall_ns"]) for r in events if r["family"] in groups)/1e9
        def joined(*keys):
            return sum(int(r[k+"_ns"]) for r in rows for k in keys)/1e9
        positions = sum(int(r.get("chunks",6)) for r in rows)*256
        singles = (751*40*256-positions)//256
        assert positions==750*38*256 and singles==751*2+38
        print(version,len(rows),"full windows,",singles,"single chunks across layers")
        print("Window span, summed gate32, down16, gap, overlap (s)",
              *(round(joined(k),5) for k in ("span","gate32","down16","gap","overlap")))
        families = ("route_lists","gate_panel","down","single_lists","single_gate","single_down")
        print("Exclusive routing incl singles (s)",round(seconds(*families),5),
              {f:round(seconds(f),5) for f in families})


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export needs both private Systems captures.")
    if sys.argv[1:]:
        save("control",list(route_cost.capture(PRIOR,131)))
        save("stages",list(route_cost.capture(BASE,147,mixed=True)))
    check()
