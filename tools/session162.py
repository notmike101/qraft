"""Full fresh review with streaming verification in both arms and ten-chunk prefill enabled."""
from pathlib import Path
import subprocess
import sys

from isa161 import BINARY, NATIVE
from opening58 import B, digest, process, read
from session59 import idle, record
from session69 import check as check_trace
from session74 import audit_session
from session147 import save_turns
from session154 import classify, SHAPES
import session161
from sweep154 import plan
from thermal69 import check_products, products, shapes
from tiles94 import save as write
import timeline71
from trials62 import validate
from trials161 import PAIRS

SOURCE = "agent161-cache-stream161"
BASE = Path("profiles/v162-session")
EXE = Path("build/v4-v162-session.exe")
VERSIONS = {161:session161.BASE,162:BASE}


def save(name,rows):
    write(162,name,rows)


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    at = args.index("--stream-narrow")+1
    assert args[at-2]=="--eight-chunks" and "--ten-chunks" not in args
    args.insert(at,"--ten-chunks")
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


def export():
    prev = session161.BASE
    log = audit_session(SOURCE,PAIRS,prev.with_suffix(".csv"),prev.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),plan(True),save)
    for flag in ("pack_norm","prompt_taps","group_delta","fold_mixer","inject_mixer","pair_values",
                 "eight_chunks","stream_narrow","ten_chunks"):
        assert flag+"=1" in log.splitlines()
    assert "anchor=unused " in log
    save_turns(log,save)
    save("products",list(products(BASE,162)))
    save("timeline",list(timeline71.compute(VERSIONS,classify,by_grid=True)))
    save("periods",list(shapes(BASE,SHAPES)))
    save("attention",list(shapes(prev,(("pairedValues",17,4,256),SHAPES[-1]))))


def check():
    check_trace(162,161,BINARY,fused=True,schedule=plan,batch=2560,compact_down=True,quad_gate=True)
    timeline71.check(VERSIONS,162)
    check_products(162)
    assert read(B/"v162-checks.csv")==read(B/"v161-checks.csv")
    for key in ("chunks","h2d_copies","h2d_bytes","d2d_bytes"):
        assert len({sum(int(r[key]) for r in read(B/f"v{v}-sweeps.csv")) for v in VERSIONS})==1,key
    for a,b in zip(read(B/"v161-profile-turns.csv"),read(B/"v162-profile-turns.csv"),strict=True):
        assert all(a[k]==b[k] for k in a if k!="free")
        assert int(b["free"])>=640*2**20
    for a,b in zip(read(B/"v161-targets.csv"),read(B/"v162-targets.csv"),strict=True):
        assert all(a[k]==b[k] for k in ("turn","step","width","nodes"))
    for v in VERSIONS:
        rows = read(B/f"v{v}-verification.csv")
        for w,name,n in ((1,"streamGdn",944*30),(1,"subwarpInput",944*10),(2,"streamPair",889*40)):
            row, = (r for r in rows if int(r["width"])==w and r["kernel"]==name)
            assert int(row["calls"])==n
            print(v,w,name,n,"summed/exclusive s",*(int(row[k])/1e9 for k in ("kernel_ns","exclusive_ns")))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["child"],["capture"],["export"]):
        raise SystemExit("Enable assertions. Capture and export require private artifacts.")
    if sys.argv[1:]==["child"]:
        assert digest(EXE.read_bytes())==BINARY
        subprocess.run([EXE,*options()],input=b"next\n"*3,check=True)
    elif sys.argv[1:]==["capture"]:
        idle()
        validate(SOURCE,True,True,PAIRS)
        record(SOURCE,BINARY,EXE,BASE,__file__,options(),source_exe=NATIVE,flush_ms=50)
    else:
        if sys.argv[1:]:
            export()
        check()
