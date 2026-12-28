"""Profile the v85 gate with only the Q6 pair launch bounds changed."""
from contextlib import closing
import csv
from pathlib import Path
import re
import sqlite3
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
BASE = Path("profiles/v87-session")
EXE = Path("build/v4-v87-session.exe")
NATIVE = Path("build/blocks87/spec150.exe")
BINARY = "5217445f5f708f9f8da0ee349a4de9a9e5e059dee908f8af44d47e734a968f35"
VERSIONS = {85:session85.BASE,87:BASE}


def save(name,rows):
    with (B/f"v87-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    args.insert(args.index("--quad-gate")+1,"--q6-blocks")
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


def pairs():
    # Both launch bounds have the same grid. Check the actual specialization.
    for version,base in VERSIONS.items():
        uri = base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
        with closing(sqlite3.connect(uri,uri=True)) as db:
            windows = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='prefill layer sweep' ORDER BY start")
            for (a,b),span in zip(windows,read(B/f"v{version}-sweeps.csv"),strict=True):
                data = db.execute("""SELECT s.value,count(*),sum(k.end-k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k
                         JOIN StringIds s ON s.id=k.demangledName WHERE k.start>=? AND k.end<=?
                         AND k.gridY=816 AND s.value LIKE 'void compact_down::project<%'
                         GROUP BY 1 ORDER BY 1""",(a,b))
                for symbol,n,ns in data:
                    dtype,rows,width,blocks = map(int,re.findall(r"\(int\)(\d+)",symbol)[:4])
                    assert rows==4 and width==16 and dtype in (13,14)
                    yield dict(version=version,start_token=span["start_token"],down=dtype-8,
                               blocks=blocks,calls=n,summed_ns=ns)


def export():
    expected = plan(True)
    log = audit_session(SOURCE,PAIRS,session85.BASE.with_suffix(".csv"),session85.BASE.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),expected,save)
    assert all(k+"=1" in log.splitlines() for k in ("lean_reserve","quad_gate","compact_down","q6_blocks"))
    assert "anchor=unused " in log and expected.logs["draft_shadow="][0] in log.splitlines()
    save("pairs",list(pairs()))
    save("timeline",list(timeline71.compute(VERSIONS,session85.classify)))
    save("periods",list(shapes(BASE,session85.SHAPES)))
    save("products",list(products(BASE,87)))


def check():
    check_trace(87,85,BINARY,fused=True,schedule=plan,batch=1536,compact_down=True,quad_gate=True)
    account74.check(VERSIONS,87,((85,6),(87,6)),compact_down=(85,87),quad_gate=(85,87))
    data = read(B/"v87-pairs.csv")
    assert len(data)==12
    for v in VERSIONS:
        grids = read(B/f"v{v}-shapes.csv")
        for span,prior in zip(read(B/f"v{v}-sweeps.csv"),read(B/"v85-sweeps.csv"),strict=True):
            assert all(span[k]==prior[k] for k in ("chunks","start_token","h2d_bytes","h2d_copies","d2d_bytes"))
            start = span["start_token"]
            subset = [r for r in data if r["start_token"]==start and int(r["version"])==v]
            assert [(int(r["down"]),int(r["blocks"])) for r in subset]==[(5,3),(6,4 if v==87 else 3)]
            grid, = [r for r in grids if r["start_token"]==start and r["kernel"]=="project" and r["grid_y"]=="816"]
            assert sum(int(r["calls"]) for r in subset)==int(grid["calls"])
            assert sum(int(r["summed_ns"]) for r in subset)==int(grid["elapsed_ns"])
    for a,b in zip(data[:6],data[6:],strict=True):
        assert all(a[k]==b[k] for k in ("start_token","down","calls"))
        print("pair",a["start_token"],a["down"],a["calls"],a["summed_ns"],b["summed_ns"])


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
