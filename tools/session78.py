"""Validate the live sweep, all routed decisions and the full speculative review."""
import csv
from pathlib import Path
import subprocess
import sys

import account74
import session76
from opening58 import B, digest, process, read
from session59 import idle, record
from session69 import check as check_trace
import session74
from sweep76 import plan
from thermal69 import products, shapes
import timeline71
from trials62 import validate
from trials76 import PAIRS

SOURCE = "agent76-cache-drain76"
BASE = Path("profiles/v78-session")
EXE = Path("build/v4-v78-session.exe")
NATIVE = Path("build/fold78/spec150.exe")
BINARY = "b6f8b01cc08e64dfb3c0a971ed48ee760024ad511bff43dc3d15f87bfc6676f4"
VERSIONS = {76:session76.BASE,78:BASE}


def save(name,rows):
    with (B/f"v78-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def classify(symbol):
    if "prompt_fold::projection<" in symbol:
        return "q8"
    return account74.classify(symbol)


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    args.insert(args.index("--drain-sweep")+1,"--fold-q8")
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


def export():
    expected = plan(True)
    log = session74.audit_session(SOURCE,PAIRS,session76.BASE.with_suffix(".csv"),
                                  session76.BASE.with_suffix(".bin"),
                                  BINARY,EXE,BASE,__file__,options(),expected,save)
    assert "fold_q8=1" in log.splitlines()
    assert "drain_sweep=1" in log.splitlines()
    assert expected.logs["draft_shadow="][0] in log.splitlines()
    save("timeline",list(timeline71.compute(VERSIONS,classify)))
    save("periods",list(shapes(BASE,account74.SHAPES)))
    save("products",list(products(BASE,78)))


def check_dispatch(version):
    data = read(B/f"v{version}-shapes.csv")
    rows = read(B/f"v{version}-products.csv")
    pack,project = ("pack","projection") if version==78 else ("zipPositions","zippedPrompt")
    for span in read(B/f"v{version}-sweeps.csv"):
        start = span["start_token"]
        kernels = [r for r in data if r["start_token"]==start]
        for n in (256,512):
            product, = [r for r in rows if r["start_token"]==start and int(r["inputs"])==n]
            packs = [r for r in kernels if r["kernel"]==pack and int(r["grid_x"])==n//256]
            assert sum(int(r["calls"]) for r in packs)==int(product["calls"])
            assert sum(4*int(r["grid_y"])*int(r["calls"]) for r in packs)==int(product["rows"])
            # The old K=256 and K=512 grids also serve other sizes.
            # In v78 the two folded symbols can be checked separately.
            if version==78:
                grids = [r for r in kernels if r["kernel"]==project and int(r["grid_z"])==int(product["outputs"])//64]
                for key in ("calls","elapsed_ns"):
                    assert sum(int(r[key]) for r in grids)==int(product[key])
                assert sorted((int(r["grid_y"]),r["calls"]) for r in packs)==sorted(
                    (4*int(r["grid_y"]),r["calls"]) for r in grids)
    total = sum(int(r["elapsed_ns"]) for r in rows if int(r["inputs"]) in (256,512))
    total += sum(int(r["elapsed_ns"]) for r in data if r["kernel"]==pack and int(r["grid_x"]) in (1,2))
    print(version,"summed selected Q8 products including packs, s",total/1e9)


def check():
    check_trace(78,76,BINARY,fused=True,schedule=plan,batch=1536)
    account74.check(VERSIONS,78,((76,6),(78,6)))
    for version in VERSIONS:
        check_dispatch(version)
        spans = read(B/f"v{version}-sweeps.csv")
        assert len(spans)==3
        assert sum(int(r["chunks"]) for r in spans)==751
        for r in spans:
            assert int(r["h2d_copies"])==16
            assert int(r["h2d_bytes"])==15*486539264+int(r["chunks"])*256*2308
        assert sum(int(r["d2d_bytes"]) for r in spans)==sum(
            int(r["d2d_bytes"]) for r in read(B/"v76-sweeps.csv"))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["child"]:
        assert digest(EXE.read_bytes())==BINARY
        subprocess.run([EXE,*options()],input=b"next\n"*3,check=True)
    elif sys.argv[1:]==["capture"]:
        idle()
        validate(SOURCE,True,True,PAIRS)
        record(SOURCE,BINARY,EXE,BASE,__file__,options(),source_exe=NATIVE)
    elif sys.argv[1:]==["export"]:
        export()
        check()
    else:
        assert len(sys.argv)==1
        check()
