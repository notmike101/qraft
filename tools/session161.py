"""Profile streaming Q8 loads with eight-chunk windows on a fresh four-turn review."""
from pathlib import Path
import subprocess
import sys

from isa161 import BINARY, NATIVE
from tiles94 import save as write
import session147
from opening58 import B, digest, process, read
from session59 import idle, record
from session74 import audit_session
import session131
from sweep147 import plan
from thermal69 import products, shapes
import timeline71
from trials62 import validate
from trials147 import PAIRS

SOURCE = "agent147-cache-eight147"
BASE = Path("profiles/v161-session")
EXE = Path("build/v4-v161-session.exe")
VERSIONS = {147:session147.BASE,161:BASE}
SHAPES = session147.SHAPES


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    at = args.index("--eight-chunks")+1
    args[at:at] = ["--stream-narrow"]
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


classify = session147.classify


def save(name,rows):
    write(161,name,rows)


def export():
    prev = session147.BASE
    log = audit_session(SOURCE,PAIRS,prev.with_suffix(".csv"),prev.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),plan(True),save)
    assert all(flag+"=1" in log.splitlines() for flag in ("pack_norm","prompt_taps","group_delta",
                                                         "fold_mixer","inject_mixer","pair_values","eight_chunks","stream_narrow"))
    assert "anchor=unused " in log and "quad_index=1" not in log and "prefill_select=1" not in log
    assert "lane_delta=1" not in log and "q6_blocks=1" not in log and "fold_q6=1" not in log
    assert "bounded_values=1" not in log and "prompt_filter=1" not in log
    session147.save_turns(log,save)
    save("products",list(products(BASE,161)))
    save("timeline",list(timeline71.compute(VERSIONS,classify,by_grid=True)))
    save("periods",list(shapes(BASE,SHAPES)))
    save("attention",list(shapes(prev,(("pairedValues",17,4,256),SHAPES[-1]))))


def check():
    session131.compare_profiles(147,161,BINARY,VERSIONS,("pairedValues",17),("pairedValues",17),schedule=plan,batch=2048)
    assert read(B/"v161-checks.csv")[1:]==read(B/"v147-checks.csv")[1:]
    for suffix,skip in (("profile-turns","free"),("products","elapsed_ns")):
        for a,b in zip(read(B/f"v147-{suffix}.csv"),read(B/f"v161-{suffix}.csv"),strict=True):
            assert all(a[k]==b[k] for k in a if k!=skip)
            if skip=="free":
                assert int(b["free"])>=640*2**20
    for version in (147,161):
        rows = read(B/f"v{version}-verification.csv")
        for w,name,n in ((1,"streamGdn" if version==161 else "narrowInput",944*30),
                         (1,"subwarpInput",944*10),(2,"streamPair" if version==161 else "jointPanel",889*40)):
            row, = (r for r in rows if int(r["width"])==w and r["kernel"]==name)
            assert int(row["calls"])==n
            print(version,w,name,n,"summed/exclusive s",*(int(row[k])/1e9 for k in ("kernel_ns","exclusive_ns")))
        for w in (1,2):
            target = [r for r in read(B/f"v{version}-targets.csv") if int(r["width"])==w]
            assert len(target)==(944 if w==1 else 889)
            print(version,w,"target / GPU s",*(sum(int(r[k]) for r in target)/1e9 for k in ("target_ns","busy_ns")))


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
