"""Check instruction identity before combining row aging with split cold gates."""
from pathlib import Path
import sys

from isa103 import compare
from opening58 import B, read
from tiles94 import save

NATIVE = Path("build/aging128/spec150.exe")
BINARY = "105205d4d614bec40b8d06a5ca052621a335bfb0b30ea4f21d8316ed9d0db346"


def check():
    control = {r["symbol"]:r for r in read(B/"v121-instructions.csv")}
    assert len(control)==515
    additions = {f"_Z10lookupBankILb1ELb{q}ELb1ELb1ELb1ELb1EEvP9DirectoryPifiS2_PKfPfPh" for q in (0,1)}
    for r in read(B/"v128-instructions.csv"):
        if r["symbol"] in additions:
            additions.remove(r["symbol"])
            assert int(r["count"])>0 and len(r["sha256"])==64
        else:
            assert r==control.pop(r["symbol"]),r["symbol"]
    assert not control and not additions
    print("All 515 v121 kernels unchanged. Two new batched lookup kernels.")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Optional: export with original build.")
    if sys.argv[1:]:
        save(128,"instructions",list(compare(NATIVE,BINARY)))
    check()
