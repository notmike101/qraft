"""Pair the 64-thread recurrent reader with the folded gate and Q6_K down path."""
from pathlib import Path
import subprocess
import sys

from isa218 import NATIVE,BINARY,check as check_isa
from opening58 import B,digest,process,read
from route_cost import capture
from session59 import idle,record
from session74 import audit_session
import session105
import session147
import session209
from sweep147 import plan
from thermal69 import products,shapes,check_products
from tiles94 import save as write
import timeline71
from trials62 import validate
from trials147 import PAIRS

SOURCE = session209.SOURCE
BASE = Path("profiles/v218-session")
EXE = Path("build/v4-v218-session.exe")
FLAGS = ("--lane-delta","--lane-delta-64","--paired-experts")
MODE = "both"
SHAPES = tuple(("reader",512,1,1) if k=="deltaGroup" else (k,x,y,z)
               for k,x,y,z in session209.SHAPES)


def save(name,rows):
    write(218,name,rows)


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    at = args.index("--eight-chunks")+1
    return [*args[:at],*FLAGS,MODE,*args[at:],"--audit-draws",str(BASE.with_suffix(".csv")),
            "--audit-prefill",str(BASE.with_suffix(".bin"))]


def classify(symbol,x,y,z):
    if symbol.startswith("void lane_delta::producer<"):
        assert symbol.startswith("void lane_delta::producer<(int)4, (bool)0, (bool)0>(")
        assert (x,y,z)==(64,256,1)
        return "prompt_taps"
    if symbol.startswith("void lane_delta::reader<"):
        assert symbol.startswith("void lane_delta::reader<(int)4, (bool)0, (int)8>(")
        assert (x,y,z)==(512,1,1)
        return "recurrence"
    return session209.classify(symbol,x,y,z)


def export():
    prev = session147.BASE
    log = audit_session(SOURCE,PAIRS,prev.with_suffix(".csv"),prev.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),plan(True),save)
    assert "paired_experts="+MODE in log.splitlines()
    assert all(k+"=1" in log.splitlines() for k in ("lane_delta","lane_delta_64","eight_chunks","prompt_taps","group_delta"))
    assert all(k+"=1" not in log.splitlines() for k in ("reuse_prefill","ten_chunks","stream_narrow"))
    session147.save_turns(log,save)
    save("stages",list(capture(BASE,218,mixed=True,paired=MODE)))
    save("timeline",list(timeline71.compute({218:BASE},classify,by_grid=True)))
    save("products",list(products(BASE,218)))
    save("periods",list(shapes(BASE,SHAPES,aliases={"product":"project"})))
    check_products(218)
    save("joined",list(session105.joined({147:prev,218:BASE},classify)))


def check(study=218,*,binary=BINARY,verification=147,expected_calls=None):
    session209.check(study,binary,verification=verification,expected_calls=expected_calls)
    rows = read(B/f"v{study}-shapes.csv")
    assert not any(r["kernel"] in ("deltaGroup","prepareJournal") for r in rows)
    for span in read(B/f"v{study}-sweeps.csv"):
        for key,blocks,threads in (("producer",64,128),("reader",512,64)):
            row, = [r for r in rows if r["kernel"]==key and r["start_token"]==span["start_token"]]
            assert int(row["calls"])==30*int(span["chunks"])
            assert (int(row["grid_x"]),int(row["block_x"]))==(blocks,threads)
    joined = iter(read(B/f"v{study}-joined.csv"))
    for version in (147,study):
        table = read(B/f"v{version}-timeline.csv")
        for sweep in read(B/f"v{version}-sweeps.csv"):
            t = sweep["start_token"]
            samples = [next(joined) for _ in range(30*int(sweep["chunks"]))]
            for i,r in enumerate(samples):
                assert (int(r["version"]),r["start_token"],int(r["ordinal"]))==(version,t,i)
                assert all(int(v)>0 for k,v in r.items() if k.endswith("_ns"))
            for stage,family in enumerate(("prompt_taps","recurrence","gated"),1):
                kernel, = [r for r in table if int(r["version"])==version and r["family"]==family and r["start_token"]==t]
                assert int(kernel["calls"])==len(samples)
                assert sum(int(r[f"stage{stage}_ns"]) for r in samples)==int(kernel["summed_ns"])
            print(version,t,len(samples),"joined seconds",sum(int(r["joined_ns"]) for r in samples)/1e9)
    assert next(joined,None) is None


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    if sys.argv[1:]==["child"]:
        assert digest(EXE.read_bytes())==BINARY
        subprocess.run([EXE,*options()],input=b"next\n"*3,check=True)
    elif sys.argv[1:]==["capture"]:
        idle()
        check_isa()
        validate(SOURCE,True,True,PAIRS)
        record(SOURCE,BINARY,EXE,BASE,__file__,options(),source_exe=NATIVE,flush_ms=50)
    elif sys.argv[1:]==["export"]:
        export()
        check()
    else:
        assert len(sys.argv)==1
        check()
