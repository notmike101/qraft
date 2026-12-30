"""Use v219 prefill with staged draft inputs. Compare the full proposal audit."""
from pathlib import Path
import subprocess
import sys

from isa220 import NATIVE, BINARY, check as check_isa
from opening58 import B, digest, read
from session59 import idle, record
from session219 import SOURCE, SHAPES
import session219
from tiles94 import save as write
from trials62 import validate
from trials147 import PAIRS
import draft220

BASE = Path("profiles/v220-session")
EXE = Path("build/v4-v220-session.exe")
FLAGS = (*session219.FLAGS, "--stage-draft")


def save(name,rows):
    write(220,name,rows)


def options():
    return session219.options(BASE,FLAGS)


def check():
    session219.check(220,BINARY)
    assert read(B/"v220-audit.csv")==read(B/"v219-audit.csv")
    assert read(B/"v220-checks.csv")[1:]==read(B/"v219-checks.csv")[1:]
    draft220.check()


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
        session219.export(220,BINARY,EXE,BASE,__file__,FLAGS,save)
        save("draft",[r for v in (219,220) for r in draft220.capture(v)])
        check()
    else:
        assert len(sys.argv)==1
        check()
