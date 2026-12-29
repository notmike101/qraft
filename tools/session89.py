"""Profile the v85 gate with only the residual mixer changed."""
import csv
from pathlib import Path
import subprocess
import sys

import account74
from opening58 import B, digest, process, read
from session59 import idle, record
from session69 import check as check_trace
from session74 import audit_session
import session85
from sweep76 import plan
from thermal69 import products, shapes
import timeline71
from trials62 import validate
from trials85 import PAIRS

SOURCE = "agent85-cache-quad85"
BASE = Path("profiles/v89-session")
EXE = Path("build/v4-v89-session.exe")
NATIVE = Path("build/norm89/spec150.exe")
BINARY = "221f30e27f2f3ad8ea40df257c974a12ccf313292319da4153e4ef0ffdf3bd85"
VERSIONS = {85:session85.BASE,89:BASE}


def save(name,rows):
    with (B/f"v89-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    args.insert(args.index("--quad-gate")+1,"--pack-norm")
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


def mixer_family(symbol):
    for prefix,tag in (("packed_norm::normalize","packed"),("packed_norm::activatePositions","act_pack"),
                       ("packed_norm::combine","packed_mix"),("zippedPrompt<(int)8192,","low"),
                       ("zippedPrompt<(int)256,","up"),("zipPositions<(int)4, (int)8192,","zip_large"),
                       ("zipPositions<(int)4, (int)256,","zip_low")):
        if prefix in symbol:
            return tag
    for name in ("norm","activate","mix"):
        if symbol.startswith(name+"("):
            return name
    return "other"


def export():
    expected = plan(True)
    log = audit_session(SOURCE,PAIRS,session85.BASE.with_suffix(".csv"),session85.BASE.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),expected,save)
    assert all(k+"=1" in log.splitlines() for k in ("lean_reserve","quad_gate","compact_down","pack_norm"))
    assert "anchor=unused " in log and expected.logs["draft_shadow="][0] in log.splitlines()
    save("mixer",list(timeline71.compute(VERSIONS,mixer_family)))
    save("timeline",list(timeline71.compute(VERSIONS,session85.classify)))
    save("periods",list(shapes(BASE,session85.SHAPES)))
    save("products",list(products(BASE,89)))


def check():
    check_trace(89,85,BINARY,fused=True,schedule=plan,batch=1536,compact_down=True,quad_gate=True)
    account74.check(VERSIONS,89,((85,6),(89,6)),compact_down=(85,89),quad_gate=(85,89))
    data = read(B/"v89-mixer.csv")
    count = 0
    for v in VERSIONS:
        stages = {"low","up"} | ({"packed","act_pack","packed_mix"} if v==89 else
                                 {"norm","zip_large","activate","zip_low","mix"})
        for span,prior in zip(read(B/f"v{v}-sweeps.csv"),read(B/"v85-sweeps.csv"),strict=True):
            assert all(span[k]==prior[k] for k in ("chunks","start_token","h2d_bytes","h2d_copies","d2d_bytes"))
            subset = [r for r in data if r["start_token"]==span["start_token"] and int(r["version"])==v]
            count += len(subset)
            assert len(subset)==len({r["family"] for r in subset})
            assert {r["family"] for r in subset}-{"other","concurrent_kernels","no_kernel"}==stages
            for r in subset:
                if r["family"] in stages:
                    assert int(r["calls"])==80*int(span["chunks"]),r
                    assert 0<int(r["wall_ns"])<=int(r["summed_ns"])
                assert int(r["wall_ns"])==int(r["alone_ns"])+int(r["with_copy_ns"])
                assert 0<=int(r["with_h2d_ns"])<=int(r["with_copy_ns"])
            for key,target in (("calls","calls"),("summed_ns","summed_ns"),("wall_ns","span_ns"),
                               ("with_h2d_ns","h2d_ns")):
                assert sum(int(r[key]) for r in subset)==int(span[target])
            print("mixer",v,span["start_token"],sum(int(r["wall_ns"]) for r in subset if r["family"] in stages))
    assert count==len(data)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["child"]:
        assert digest(EXE.read_bytes())==BINARY
        subprocess.run([EXE,*options()],input=b"next\n"*3,check=True)
    elif sys.argv[1:]==["capture"]:
        idle()
        validate(SOURCE,True,True,PAIRS)
        record(SOURCE,BINARY,EXE,BASE,__file__,options(),source_exe=NATIVE,flush_ms=50)
    elif sys.argv[1:]==["export"]:
        export()
        check()
    else:
        assert len(sys.argv)==1
        check()
