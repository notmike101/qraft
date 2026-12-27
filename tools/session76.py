"""Validate the live sweep, all routed decisions and the full speculative review."""
from pathlib import Path
import subprocess
import sys

import account74
from opening58 import B, digest, process, read
from session59 import idle, record
from session69 import check as check_trace
import session74
from sweep76 import plan, save
from thermal69 import products, shapes
import timeline71
from trials62 import validate
from trials74 import PAIRS

SOURCE = "agent74-cache-six74"
BASE = Path("profiles/v76-session")
EXE = Path("build/v4-v76-session.exe")
NATIVE = Path("build/drain76/spec150.exe")
BINARY = "d0f53630caed8c7882f800fc78e87e71af48887a6e3730c39c7c1c9524430693"
VERSIONS = {74:session74.BASE,76:BASE}


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    args.insert(args.index("--six-chunks")+1,"--drain-sweep")
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


def export():
    expected = plan(True)
    log = session74.audit_session(SOURCE,PAIRS,session74.DRAWS,session74.ROUTES,
                                  BINARY,EXE,BASE,__file__,options(),expected,save)
    assert "drain_sweep=1" in log.splitlines()
    assert expected.logs["draft_shadow="][0] in log.splitlines()
    save("timeline",list(timeline71.compute(VERSIONS,account74.classify)))
    save("periods",list(shapes(BASE,account74.SHAPES)))
    save("products",list(products(BASE,76)))


def check():
    check_trace(76,74,BINARY,fused=True,schedule=plan,batch=1536)
    account74.check(VERSIONS,76,((74,6),(76,6)))
    for version in VERSIONS:
        spans = read(B/f"v{version}-sweeps.csv")
        assert len(spans)==(3 if version==76 else 4)
        assert sum(int(r["chunks"]) for r in spans)==751
        for r in spans:
            assert int(r["h2d_copies"])==16
            assert int(r["h2d_bytes"])==15*486539264+int(r["chunks"])*256*2308
        assert sum(int(r["d2d_bytes"]) for r in spans)==sum(
            int(r["d2d_bytes"]) for r in read(B/"v74-sweeps.csv"))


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
