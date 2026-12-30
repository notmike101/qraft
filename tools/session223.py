"""Check the packed tail against the entire staged-draft profile."""
from pathlib import Path
import subprocess
import sys

from isa223 import NATIVE,BINARY,check as check_isa
from opening58 import B,digest,read
from session59 import idle, record
from session74 import audit_session
from session219 import SOURCE,options as make_options
import session222
from sweep147 import plan
from tiles94 import save as write
from trials62 import validate
from trials147 import PAIRS
from traffic222 import bands

BASE = Path("profiles/v223-session")
EXE = Path("build/v4-v223-session.exe")
FLAGS = (*session222.FLAGS,"--join-draft")


def save(name,rows):
    write(223,name,rows)


def options():
    return make_options(BASE,FLAGS)


def export():
    prev = session222.BASE
    schedule = plan(True)
    logs = schedule.logs["future_sweep "]
    logs[-1] = logs[-1].replace("borrowed=70","borrowed=72")
    log = audit_session(SOURCE,PAIRS,prev.with_suffix(".csv"),prev.with_suffix(".bin"),
                        BINARY,EXE,BASE,__file__,options(),schedule,save)
    assert "sweep_tail pos=192256 rows=318 first=128 second=190" in log
    assert all(k[2:].replace("-","_")+"=1" in log.splitlines() for k in FLAGS if k!="--sweep-tail")
    save("traffic",[row for v in (220,223) for row in bands(v)])


def check():
    assert read(B/"v223-audit.csv")==read(B/"v220-audit.csv")
    checks = read(B/"v223-checks.csv")
    assert checks[0]["sha256"]==BINARY
    assert checks[1:]==read(B/"v220-checks.csv")[1:]
    assert len(read(B/"v223-targets.csv"))==2429
    a,b,c,d = read(B/"v223-traffic.csv")
    assert [(r["version"],r["phase"]) for r in (a,b,c,d)]==[
        ("220","sweep"),("220","after"),("223","sweep"),("223","after")]
    assert a["large_bytes"]==c["large_bytes"] and a["large_copies"]==c["large_copies"]=="15"
    assert int(b["large_bytes"])==12650020864 and int(b["large_copies"])==78
    assert int(c["h2d_bytes"])-int(a["h2d_bytes"])==318*2308
    assert int(d["h2d_bytes"])==0
    assert sum(int(r["h2d_bytes"]) for r in (a,b))-int(c["h2d_bytes"])==int(b["large_bytes"])
    for u,v in ((a,b),(c,d)):
        print(u["version"],"last sweep to draft restore",sum(int(r["span_ns"]) for r in (u,v))/1e9,
              "exposed H2D",sum(int(r["h2d_outside_ns"]) for r in (u,v))/1e9)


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
