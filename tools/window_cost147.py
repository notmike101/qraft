"""Compare equal assignment counts and price each routed grid in the v147 traces."""
from collections import Counter, defaultdict
import sys

from opening58 import B, read
from window145 import CHUNK, STAGES, layouts


def by_layer(wide):
    version = 147 if wide else 131
    name = "stages" if wide else "control"
    windows = iter(read(B/f"v147-{name}.csv"))
    traffic = iter(r for r in read(B/"v145-groups.csv") if int(r["wide"])==wide)
    assert read(B/f"v{version}-checks.csv")[1:]==read(B/"v143-checks.csv")[1:]
    totals = defaultdict(Counter)
    for scan,sizes in layouts(True,wide):
        start = scan["start"]*CHUNK
        full = [n for n in sizes if n>1]
        # Projection weights roll in by layer through 13. Once resident,
        # the suffix runs all 26 layers of each window before the next.
        order = [(l,n) for l in range(2,14) for n in full]
        order.extend((l,n) for n in full for l in range(14,40))
        observed = Counter()
        for i,(layer,n) in enumerate(order):
            row = next(windows)
            assert (int(row["start_token"]),int(row["ordinal"]))==(start,i)
            assert int(row.get("chunks",6))==n
            assert int(row["down"])==(5 if layer<16 else 6)
            observed[layer,n]+=1
            totals[layer].update({key:int(row[key+"_ns"]) for key in STAGES})
        pos = start
        for n in sorted(set(full),reverse=True):
            for layer in range(2,40):
                data = {k:int(v) for k,v in next(traffic).items()}
                assert (data["start"],data["layer"],data["parts"])==(pos,layer,n)
                assert data["windows"]==observed[layer,n]==full.count(n)
                assert data["assignments"]==data["windows"]*n*CHUNK*8
                totals[layer].update({k:data[k] for k in {*STAGES.values(),"assignments"}})
            pos += full.count(n)*n*CHUNK
    assert next(windows,None) is None and next(traffic,None) is None
    return totals


def report():
    old,new = by_layer(False),by_layer(True)
    assert old.keys()==new.keys()==set(range(2,40))
    assert all(old[l]["assignments"]==new[l]["assignments"]==750*CHUNK*8 for l in old)
    print("Grid, live tiles old/new, summed old/estimated/new seconds, saved seconds")
    sums = Counter()
    for grid,tile in STAGES.items():
        counts = [sum(layer[tile] for layer in arm.values()) for arm in (old,new)]
        # Hold each layer's time per live tile constant to test the v145
        # hypothesis. Empty blocks, launch costs and clocks can break it.
        baseline = sum(row[grid] for row in old.values())
        estimate = sum(old[l][grid]*new[l][tile]/old[l][tile] for l in old)
        actual = sum(row[grid] for row in new.values())
        sums.update(old=baseline,estimated=estimate,new=actual)
        print(grid,*counts,*(round(t/1e9,5) for t in (baseline,estimate,actual,baseline-actual)))
    print("Seven grids, estimated and observed savings in summed seconds",
          *(round((sums["old"]-sums[k])/1e9,5) for k in ("estimated","new")))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:]:
        raise SystemExit("Run with assertions enabled, without arguments.")
    report()
