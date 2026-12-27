"""Check dense-to-sparse boundaries and production attention specializations."""
from pathlib import Path
import json
import sys

from opening58 import B, read
from session67 import save
from shared65 import COUNTS, verify

BINARY = "f2480ae3ff1174cb9087941048b5876d42849df4c24be6d5ab1b02333754e1a9"
SEEDS = (67,68)
WIDTHS = (1,2,3,4,6,8,240,256)
PROBES = (256,2)


def inputs():
    for seed in SEEDS:
        base = Path(f"results/v67-edges-{seed}")
        verify(base,BINARY)
        assert not base.with_suffix(".err").read_bytes()
        rows = read(base.with_suffix(".csv"))
        assert all(int(row["seed"])==seed for row in rows)
        yield from rows


def counters():
    for batch in PROBES:
        base = Path(f"profiles/v67-edges-{batch}")
        verify(base,BINARY)
        assert json.loads(base.with_suffix(".args").read_bytes())==["67",str(batch)]
        units,*pair = read(Path(str(base)+"-raw.csv"))
        assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in pair})==1
        for heads,r in zip((4,8),pair,strict=True):
            assert "attendTile" in r["Kernel Name"] and r["CC"]=="8.6"
            yield dict(batch=batch,heads=heads,grid=r["Grid Size"],block=r["Block Size"],
                       **{k:r[v].replace(",","") for k,v in COUNTS.items()})


def check():
    rows = read(B/"v67-edges.csv")
    it = iter(rows)
    for seed in SEEDS:
        cases = [(n,256) for n in range(1,2050,256)]
        cases += [(n-b+1,b) for n in (2053,150000,192574,251669,262144) for b in WIDTHS]
        for first,b in cases:
            item = next(it)
            valid = sum((min(n//4,512)*4+n%4+63)//64 for n in range(first,first+b))
            assert [int(item[k]) for k in ("seed","first","batch","partial_floats","output_floats")]==[
                seed,first,b,valid*16*258,4*b*4096]
    assert next(it,None) is None
    print("cases",len(rows),"words",*[sum(int(r[k]) for r in rows) for k in ("partial_floats","output_floats")])
    it = iter(read(B/"v67-edge-compute.csv"))
    for b in PROBES:
        for h in (4,8):
            r = next(it)
            assert (int(r["batch"]),int(r["heads"]))==(b,h)
            assert r["grid"]==f"(33, {16//h}, {b})" and r["block"]=="(256, 1, 1)"
            assert all(float(r[k])>=0 for k in COUNTS)
            print(b,h,*(r[k] for k in ("inst","global_ld","l2_read","registers","local_ld","occupancy_pct")))
    assert next(it,None) is None


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("run with assertions enabled")
    if sys.argv[1:]:
        save("edges",list(inputs()))
        save("edge-compute",list(counters()))
    check()
