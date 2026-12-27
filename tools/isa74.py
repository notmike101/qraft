"""Verify instruction equivalence before attributing a six-window change."""
from collections import Counter
import sys
from pathlib import Path

from basalt70 import functions, instructions
from opening58 import B, read, digest
from session74 import BINARY, NATIVE
from strip73 import BINARY as PREVIOUS
from sweep74 import save

PROBE = Path("build/six74/group_span.exe")
HASH = "cf98084f9b7d055974202665fbfc3633dad3b102185a670303d5e0c610e631e8"


def compare():
    old = Path("build/group73/group_span.exe")
    assert digest(old.read_bytes())==PREVIOUS and digest(PROBE.read_bytes())==HASH
    assert digest(NATIVE.read_bytes())==BINARY
    live = functions(NATIVE)
    controls = {r["symbol"]:r for r in read(B/"v71-instructions.csv") if r["group"]=="control"}
    six = [s for s in live if "RouteGroupsILi1536E" in s]
    four = [s for s in live if "fusion_window" in s and "RouteGroupsILi1024E" in s]
    assert len(six)==15 and len(four)==7
    shared = sorted(six+four)
    past = instructions(old,shared)
    probe = instructions(PROBE,shared)
    engine = instructions(NATIVE,shared+list(controls))
    for k,(count,sha) in sorted(engine.items()):
        base_size,base = past[k] if k in past else (int(controls[k]["live_inst"]),controls[k]["live_sha256"])
        yield dict(group="six" if k in six else "four" if k in four else "control",symbol=k,
                   reference_count=base_size,count=count,reference=base,probe=probe[k][1] if k in probe else "",
                   engine=sha)


def check():
    rows = read(B/"v74-instructions.csv")
    assert Counter(r["group"] for r in rows)==dict(control=60,four=7,six=15)
    assert len(set(r["symbol"] for r in rows))==82
    ref = {r["symbol"]:r["live_sha256"] for r in read(B/"v71-instructions.csv") if r["group"]=="control"}
    ref.update({r["symbol"]:r["sha256"] for r in read(B/"v73-projections.csv") if r["kind"]=="probe"})
    for r in rows:
        assert r["reference_count"]==r["count"] and int(r["count"])>0
        assert r["reference"]==r["engine"] and len(r["engine"])==64,r["symbol"]
        if r["group"]!="control":
            assert r["engine"]==r["probe"]
        if r["symbol"] in ref:
            assert r["reference"]==ref.pop(r["symbol"])
    assert not ref
    print("All 82 selected engine kernels matched, including all 15 six-chunk entry points")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("instructions",list(compare()))
    else:
        assert len(sys.argv)==1
    check()
