"""Profile a complete four-turn review from empty state, separately from clean runs."""
from pathlib import Path
import subprocess
import sys

from isa209 import NATIVE,BINARY,check as check_isa
from opening58 import B, WIDTHS, digest, process, read
from route_cost import capture, STAGES
from session59 import idle, record
from session74 import audit_session
import session147
from sweep147 import plan
from tiles94 import save as write
from trials62 import validate
from trials147 import PAIRS
import timeline71
from thermal69 import products, shapes, check_products

SHAPES = tuple(({"gateGrid":"project"}.get(name,name),x,y,z)
               for name,x,y,z in session147.SHAPES)

SOURCE = "agent147-cache-eight147"
BASE = Path("profiles/v209-session")
EXE = Path("build/v4-v209-session.exe")
MODE = "both"


def save(name,rows):
    write(209,name,rows)


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    at = args.index("--eight-chunks")+1
    return [*args[:at],"--paired-experts",MODE,*args[at:],"--audit-draws",str(BASE.with_suffix(".csv")),
            "--audit-prefill",str(BASE.with_suffix(".bin"))]


def classify(name,x,y,z):
    if "six_pair::product<" in name:
        assert (x,y,z)==(128,1072,1)
        return "down"
    if "folded_gate::stage<" in name:
        assert (x,y,z)==(8,4288,1)
        return session147.classify(name.replace("folded_gate::stage<","stageGate<"),x,y,z)
    if "folded_gate::project<" in name:
        assert (x,y,z) in ((64,536,1),(64,256,1))
        return "gate_panel"
    return session147.classify(name,x,y,z)


def export():
    prev = session147.BASE
    log = audit_session(SOURCE,PAIRS,prev.with_suffix(".csv"),prev.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),plan(True),save)
    assert "paired_experts="+MODE in log.splitlines()
    assert "eight_chunks=1" in log.splitlines()
    assert all(k+"=1" not in log.splitlines() for k in ("reuse_prefill","ten_chunks","stream_narrow"))
    session147.save_turns(log,save)
    save("stages",list(capture(BASE,209,mixed=True,paired=MODE)))
    save("timeline",list(timeline71.compute({209:BASE},classify,by_grid=True)))
    costs()


def costs():
    save("products",list(products(BASE,209)))
    # Keep the v147 mixed down grid. Early windows contain Q5_K only.
    # The full stage table retains separate Q5_K and Q6_K costs.
    save("periods",list(shapes(BASE,SHAPES,aliases={"product":"project"})))
    check_products(209)


def check(study=209,binary=BINARY,*,verification=147,expected_calls=None):
    refs = {r["item"]:r for r in read(B/"v147-checks.csv")}
    data = {r["item"]:r for r in read(B/f"v{study}-checks.csv")}
    assert data["engine"]["sha256"]==binary
    for name in ("routes","draws"):
        assert data[name]==refs[name]
    assert read(B/f"v{study}-audit.csv")==read(B/"v147-audit.csv")
    turns = read(B/f"v{study}-profile-turns.csv")
    assert len(turns)==4
    for a,b in zip(read(B/"v147-profile-turns.csv"),turns,strict=True):
        assert all(a[k]==b[k] for k in a if k!="free")
        assert int(b["free"])>=640*2**20
    targets = read(B/f"v{study}-targets.csv")
    kernels = read(B/f"v{study}-verification.csv")
    assert len(targets)==2429
    for a,b in zip(read(B/"v147-targets.csv"),targets,strict=True):
        assert all(a[k]==b[k] for k in ("turn","step","width","nodes"))
    def counts(rows):
        return sorted((r["width"],r["kernel"],r["calls"]) for r in rows)
    assert counts(kernels)==counts(read(B/f"v{verification}-verification.csv"))
    for width in WIDTHS:
        parts = [r for r in kernels if int(r["width"])==width]
        rounds = [r for r in targets if int(r["width"])==width]
        assert sum(int(r["calls"]) for r in parts)==sum(int(r["nodes"]) for r in rounds)
        assert sum(int(r["exclusive_ns"]) for r in parts)==sum(int(r["busy_ns"]) for r in rounds)
    windows = read(B/f"v{study}-stages.csv")
    assert len(windows)==3572
    for old,new in zip(read(B/"v147-stages.csv"),windows,strict=True):
        assert all(old[k]==new[k] for k in ("start_token","ordinal","chunks","gate","down"))
        span = sum(int(new[k+"_ns"]) for k in STAGES)+int(new["gap_ns"])-int(new["overlap_ns"])
        assert all(int(new[k+"_ns"])>0 for k in STAGES)
        assert span==int(new["span_ns"])>0
    timeline = read(B/f"v{study}-timeline.csv")
    for a,b in zip(read(B/"v147-sweeps.csv"),read(B/f"v{study}-sweeps.csv"),strict=True):
        assert all(a[k]==b[k] for k in ("start_token","chunks","h2d_bytes","h2d_copies","d2d_bytes","d2d_copies"))
        expected = int(a["calls"]) if expected_calls is None else expected_calls[b["start_token"]]
        assert int(b["calls"])==expected
        t = [r for r in timeline if r["start_token"]==b["start_token"]]
        assert sum(int(r["calls"]) for r in t)==int(b["calls"])
        assert sum(int(r["summed_ns"]) for r in t)==int(b["summed_ns"])
    for version in (147,study):
        stage = read(B/f"v{version}-stages.csv")
        print(version,"routed span s",sum(int(r["span_ns"]) for r in stage)/1e9,
              "Q6_K main s",sum(int(r["down16_ns"]) for r in stage if r["chunks"]=="8" and r["down"]=="6")/1e9)
    print("Four exact turns and",len(windows),"verified routed windows")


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
