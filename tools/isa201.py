"""Compare the live phase benchmark with the complete v192 dispatch."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

from basalt70 import functions, instructions
from opening58 import B, digest, read
from tiles94 import save

EXE = Path("build/phase201/spec150.exe")


def export():
    names = sorted(functions(EXE))
    print(EXE,digest(EXE.read_bytes()),len(names))
    chunks = [names[i:i+48] for i in range(0,len(names),48)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        parts = pool.map(lambda chunk:instructions(EXE,chunk),chunks)
        save(201,"instructions",[dict(symbol=k,count=n,sha256=h)
                                 for part in parts for k,(n,h) in sorted(part.items())])


def check():
    old = {r["symbol"]:r for r in read(B/"v192-instructions.csv")}
    data = read(B/"v201-instructions.csv")
    current = {r["symbol"]:r for r in data}
    assert len(old)==577 and len(data)==len(current)==581 and old.keys()<=current.keys()
    added = current.keys()-old.keys()
    assert sum("lookupPhaseBank" in name for name in added)==3
    assert sum("switchPhaseHeat" in name for name in added)==1
    changed = sorted(name for name in old if old[name]!=current[name])
    print(len(old)-len(changed),"unchanged,",len(added),"added,",len(changed),"changed")
    assert not changed,changed


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Use export for the local build.")
    if sys.argv[1:]:
        export()
    check()
