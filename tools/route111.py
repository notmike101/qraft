"""Repeat the store permutation with every v105 control hash restored."""
from pathlib import Path

import fold_routes
import route109
from opening58 import B, read
from route110 import kernels, check_names

EXE = Path("build/store111/fold_store.exe")
BINARY = "c23bcca38dc2e397e8a9e75d09532edf31dbb9f9971918dc4efac8e35acced11"


if __name__=="__main__":
    fold_routes.check(3)
    route109.run(111,EXE,BINARY,kernels,check_names)
    old = {r["symbol"]:r for r in read(B/"v110-instructions.csv")}
    changed = []
    for r in read(B/"v111-instructions.csv"):
        if old.pop(r["symbol"])!=r:
            changed.append(r["symbol"])
    assert not old and len(changed)==6
    assert sum("storeGrid" in n for n in changed)==4
    assert sum("gateGrid" in n and "ELi32E" in n for n in changed)==2
    print("All 25 shared v105 kernels matched. Both folded down kernels matched v110.")
