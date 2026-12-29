"""Attribute v89 exclusive time to the exact Q8 shapes and the v92 gate grid."""
from collections import Counter, defaultdict
import re
import sys

from opening58 import B, read
from order92 import save
import session85
import session89
from timeline71 import compute, FIELDS


def classify(symbol,x,y,z):
    family = session85.classify(symbol)
    if family=="q8":
        assert symbol.startswith("void zippedPrompt<")
        k = int(re.findall(r"\(int\)(\d+)",symbol)[0])
        return f"q8/{k}x{260 if k==8192 else x*z*16}"
    if family=="gate_panel":
        if "quad_routes::gateGrid<" in symbol:
            kind,_,size = map(int,re.findall(r"\(int\)(\d+)",symbol)[:3])
            assert kind in (12,13) and size in (16,32)
            assert (x,y,z)==(64,408 if size==32 else 256,1)
            return f"gate_panel/{size}/q{kind-8}"
        return "gate_panel/remaining"
    if family=="down":
        if "compact_down::project<" in symbol:
            kind,_,size = map(int,re.findall(r"\(int\)(\d+)",symbol)[:3])
            assert kind in (13,14) and size in (8,16)
            return f"down/{size}/q{kind-8}"
        assert "matrixExpert<" in symbol
        return "down/remaining"
    if family=="other":
        name = symbol.split("(")[0].split("<")[0].split()[-1]
        return f"other/{name}"
    return family


def check():
    data = read(B/"v92-exposure.csv")
    prior = read(B/"v89-timeline.csv")
    products = read(B/"v89-products.csv")
    grids = read(B/"v89-shapes.csv")
    totals = defaultdict(Counter)
    grouped = defaultdict(Counter)
    seen = set()
    for r in data:
        start,tag = r["start_token"],r["family"]
        assert r["version"]=="89" and (start,tag) not in seen
        seen.add((start,tag))
        counts = Counter({k:int(r[k]) for k in FIELDS})
        assert min(counts.values())>=0
        assert counts["alone_ns"]+counts["with_copy_ns"]==counts["wall_ns"]
        assert counts["with_h2d_ns"]<=counts["with_copy_ns"]
        if tag not in ("no_kernel","concurrent_kernels"):
            assert counts["wall_ns"]<=counts["summed_ns"]
        grouped[start,tag.split("/")[0]].update(counts)
        totals[tag].update(counts)
    expected = {(r["start_token"],r["family"]):{k:int(r[k]) for k in FIELDS}
                for r in prior if r["version"]=="89"}
    assert grouped==expected
    for p in products:
        tag = "q8/"+p["inputs"]+"x"+p["outputs"]
        match, = [r for r in data if r["start_token"]==p["start_token"] and r["family"]==tag]
        assert match["calls"]==p["calls"] and match["summed_ns"]==p["elapsed_ns"]
    for g in grids:
        if g["kernel"] not in ("gateGrid","project"):
            continue
        if g["kernel"]=="gateGrid":
            prefix = "gate_panel/"+{"256":"16","408":"32"}[g["grid_y"]]+"/"
            expected_count = 2
        elif g["grid_y"]=="816":
            prefix = "down/16/"
            expected_count = 2
        else:
            assert g["grid_y"]=="256"
            prefix = "down/8/"+{"64":"q5","128":"q6"}[g["grid_x"]]
            expected_count = 1
        rows = [r for r in data if r["start_token"]==g["start_token"] and r["family"].startswith(prefix)]
        assert len(rows)==expected_count
        for k,col in (("calls","calls"),("summed_ns","elapsed_ns")):
            assert sum(int(r[k]) for r in rows)==int(g[col])
    print("v89 review, seconds. Only one kernel active for wall. Alone excludes copies too.")
    print("family                    summed    wall   alone")
    for tag,row in sorted(totals.items(),key=lambda p:-p[1]["wall_ns"]):
        if tag not in ("no_kernel","concurrent_kernels"):
            print(f"{tag:24s}",*(f'{row[k]/1e9:7.3f}' for k in ("summed_ns","wall_ns","alone_ns")))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("exposure",list(compute({89:session89.BASE},classify,by_grid=True)))
    else:
        assert len(sys.argv)==1
    check()
