"""Trace v192 against the audited v147 four-turn review. Keep timing trials separate."""
from pathlib import Path
import subprocess
import sys

from isa192 import BINARY, FALLBACK, NATIVE, save
from opening58 import B, digest, process, read
from session59 import idle, record
from session69 import check as check_trace
from session74 import audit_session
import session147
from sweep147 import plan
from thermal69 import check_products, products, shapes
import timeline71
from trials62 import validate
from trials147 import PAIRS

SOURCE = "agent147-cache-eight147"
BASE = Path("profiles/v192-session")
EXE = Path("build/v4-v192-session.exe")
VERSIONS = {147:session147.BASE,192:BASE}
SHAPES = tuple(({"downActivated":"parityDown","upCombined":"parityUp"}.get(name,name),x,y,z)
               for name,x,y,z in session147.SHAPES)


def options():
    _,meta = process(SOURCE)
    args = meta["args"][1:]
    args.insert(args.index("--eight-chunks")+1,"--reuse-prefill")
    return [*args,"--audit-draws",str(BASE.with_suffix(".csv")),"--audit-prefill",str(BASE.with_suffix(".bin"))]


def classify(symbol,x,y,z):
    if "signed_fold::signedFold<" in symbol:
        assert (x,y,z)==(8,128,4)
        return "q8"
    if "first_rows::project" in symbol:
        assert (x,y,z)==(4,16,192)
        return "q8"
    if "packed_norm::parityDown(" in symbol or "packed_norm::parityUp<" in symbol:
        return "q8"
    return session147.classify(symbol,x,y,z)


def fallback_counts():
    from contextlib import closing
    import sqlite3
    for version,base in VERSIONS.items():
        uri=base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
        with closing(sqlite3.connect(uri,uri=True)) as db:
            total,named,other,changed=db.execute("""
                SELECT count(*), count(s.value), sum(s.value LIKE '_Z12matrixExpertILi14%'),
                       sum(s.value=?)
                FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON s.id=k.mangledName
            """,(FALLBACK,)).fetchone()
            assert total==named and other>0 and changed==0
            yield dict(version=version,kernels=total,named=named,q6_matrix=other,changed=changed)


def export():
    prev = session147.BASE
    log = audit_session(SOURCE,PAIRS,prev.with_suffix(".csv"),prev.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),plan(True),save)
    assert all(flag+"=1" in log.splitlines() for flag in ("pack_norm","prompt_taps","group_delta",
                                                         "fold_mixer","inject_mixer","pair_values","eight_chunks","reuse_prefill"))
    assert all(flag+"=1" not in log.splitlines() for flag in
               ("signed_prompt","parity_prompt","stream_narrow","ten_chunks","q8_pairs"))
    save("fallback",list(fallback_counts()))
    session147.save_turns(log,save)
    save("timeline",list(timeline71.compute(VERSIONS,classify,by_grid=True)))
    save("products",list(products(BASE,192)))
    save("periods",list(shapes(BASE,SHAPES)))


def check_dispatch():
    """Account for every changed graph node and transfer across all sweeps."""
    from collections import Counter

    def counts(version,start):
        counts=Counter()
        for r in read(B/f"v{version}-shapes.csv"):
            if r["start_token"]==start:
                counts[(r["kernel"],int(r["grid_x"]),int(r["grid_y"]),int(r["grid_z"]),int(r["block_x"]))]+=int(r["calls"])
        return counts

    chunks=windows=0
    for a,b in zip(read(B/"v147-sweeps.csv"),read(B/"v192-sweeps.csv"),strict=True):
        assert all(a[k]==b[k] for k in ("start_token","chunks","h2d_copies","h2d_bytes","d2d_copies","d2d_bytes"))
        n=int(a["chunks"])
        prior=counts(147,a["start_token"])
        current=counts(192,b["start_token"])
        w=prior["swiglu",4096,1,1,256]
        assert w>0 and sum(prior.values())==int(a["calls"])
        assert sum(current.values())==int(b["calls"])==int(a["calls"])+3*n-w
        chunks+=n
        windows+=w
        removed={
            ("downActivated",1,32,17,128):80*n, ("upCombined",512,16,1,128):80*n,
            ("zipPositions",8,64,1,256):n, ("zippedPrompt",4,16,192,128):n,
            ("zipPositions",8,512,1,256):w, ("zippedPrompt",8,128,4,128):2*w,
            ("swiglu",4096,1,1,256):w, ("zipPositions",2,512,1,256):w,
        }
        added={
            ("parityDown",1,32,17,128):80*n, ("parityUp",512,16,1,128):80*n,
            ("match",256,1,1,256):n, ("index",1,1,1,32):n, ("pack",8,64,1,256):n,
            ("project",4,16,192,128):n, ("scatter",12,256,1,256):n,
            ("pack",8,512,1,256):w, ("signedFold",8,128,4,128):2*w, ("activatePack",2,512,1,256):w,
        }
        assert prior-current==removed,(prior-current,removed)
        assert current-prior==added,(current-prior,added)
    assert chunks==751 and windows==3534
    print("Exact launch changes across",chunks,"full chunks and",windows,"eight-chunk windows")


def check():
    check_trace(192,147,BINARY,fused=True,schedule=plan,batch=2048,compact_down=True,quad_gate=True)
    timeline71.check(VERSIONS,192)
    for v,r in zip(VERSIONS,read(B/"v192-fallback.csv"),strict=True):
        assert int(r["version"])==v and int(r["kernels"])==int(r["named"])>int(r["q6_matrix"])>0
        assert int(r["changed"])==0
    check_dispatch()
    check_products(192)
    for a,b in zip(read(B/"v147-profile-turns.csv"),read(B/"v192-profile-turns.csv"),strict=True):
        assert all(a[k]==b[k] for k in a if k!="free")
        assert int(b["free"])>=640*2**20
    for a,b in zip(read(B/"v147-targets.csv"),read(B/"v192-targets.csv"),strict=True):
        assert all(a[k]==b[k] for k in ("turn","step","width","nodes"))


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
