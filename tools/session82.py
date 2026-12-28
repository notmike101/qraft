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
BASE = Path("profiles/v82-session")
EXE = Path("build/v4-v82-session.exe")
NATIVE = Path("build/compact82/spec150.exe")
BINARY = "ad2ac81f147738c4a00fc7540ce7e5ef4762b09bf48b408e494511c59f8a312e"
VERSIONS = {76:session76.BASE,82:BASE}


SHAPES = (*account74.SHAPES[:-1],("project",128,816,1))


def save(name,rows):
    with (B/f"v82-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def classify(symbol):
    if "compact_down::project<" in symbol:
        return "down"
    return account74.classify(symbol)


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    args.insert(args.index("--drain-sweep")+1,"--compact-down")
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


def export():
    expected = plan(True)
    log = session74.audit_session(SOURCE,PAIRS,session76.BASE.with_suffix(".csv"),
                                  session76.BASE.with_suffix(".bin"),
                                  BINARY,EXE,BASE,__file__,options(),expected,save)
    assert "compact_down=1" in log.splitlines()
    assert "drain_sweep=1" in log.splitlines()
    assert expected.logs["draft_shadow="][0] in log.splitlines()
    save("timeline",list(timeline71.compute(VERSIONS,classify)))
    save("periods",list(shapes(BASE,SHAPES)))
    save("products",list(products(BASE,82)))


def check():
    check_trace(82,76,BINARY,fused=True,schedule=plan,batch=1536,compact_down=True)
    account74.check(VERSIONS,82,((76,6),(82,6)),compact_down=(82,))
    for version in VERSIONS:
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
