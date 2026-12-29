"""Attribute the shared convolution launch shape to its two history strides."""
from collections import Counter
import sys

from opening58 import B, read
from session103 import VERSIONS, save
import timeline71


def classify(symbol,x,y,z):
    if symbol.startswith("void convolution<"):
        assert (x,y,z)==(32,1,1)
        for d in (1,3):
            if symbol.startswith(f"void convolution<(int){d}>("):
                return f"conv{d}"
        raise ValueError(symbol)
    return "other"


def check():
    raw = iter(read(B/"v103-convolution.csv"))
    for version in VERSIONS:
        totals = {d:Counter() for d in (1,3)}
        for span in read(B/f"v{version}-sweeps.csv"):
            start = span["start_token"]
            ref, = [r for r in read(B/f"v{version}-shapes.csv")
                    if r["start_token"]==start and r["kernel"]=="convolution"]
            assert [int(ref[k]) for k in ("grid_x","grid_y","grid_z","block_x")]==[32,1,1,256]
            subtotal = Counter()
            for d,layers in ((1,30),(3,1)):
                r = next(raw)
                assert (int(r["version"]),r["start_token"],r["family"])==(version,start,f"conv{d}")
                c = Counter({k:int(r[k]) for k in timeline71.FIELDS})
                assert c["calls"]==int(span["chunks"])*layers
                assert c["summed_ns"]>=c["wall_ns"]==c["alone_ns"]+c["with_copy_ns"]
                assert c["with_copy_ns"]>=c["with_h2d_ns"]>=0
                subtotal.update(c)
                totals[d].update(c)
            assert subtotal["calls"]==int(ref["calls"]) and subtotal["summed_ns"]==int(ref["elapsed_ns"])
        for d,c in totals.items():
            print(version,d,c["calls"],*(round(c[k]/1e9,6) for k in timeline71.FIELDS[1:]))
    assert next(raw,None) is None


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("convolution",[r for r in timeline71.compute(VERSIONS,classify,by_grid=True)
                            if r["family"] in ("conv1","conv3")])
    else:
        assert len(sys.argv)==1
    check()
