"""Verify archived control kernels and the exact six new specializations."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

from basalt70 import functions, instructions
from opening58 import B,digest,read
from paired208 import expected
from tiles94 import save

NATIVE = Path("build/paired209/spec150.exe")
BINARY = "c0ccb372b8972c8778a975a6768d3604f66b6415d2b1fa5f471f902225fe41d8"


def export(version=209,native=NATIVE):
    names = sorted(functions(native))
    print(native,digest(native.read_bytes()),len(names),flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        parts = pool.map(lambda i:instructions(native,names[i:i+48]),range(0,len(names),48))
        save(version,"instructions",[dict(symbol=k,count=n,sha256=h)
                                 for part in parts for k,(n,h) in sorted(part.items())])


def check():
    old = {r["symbol"]:r for r in read(B/"v201-instructions.csv")}
    refs = expected()
    added = {k:r for k,r in refs.items() if "six_pair" in k or "folded_gate" in k}
    rows = read(B/"v209-instructions.csv")
    current = {r["symbol"]:r for r in rows}
    assert len(old)==581 and len(added)==6 and len(rows)==len(current)
    assert current.keys()==old.keys()|added.keys()
    changes = [k for k,v in {**old,**added}.items() if current[k]!=v]
    assert not changes,changes
    print(len(old),"identical controls,",len(added),"identical candidates")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions and use optional export")
    if sys.argv[1:]:
        export()
    check()
