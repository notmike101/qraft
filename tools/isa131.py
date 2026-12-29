"""Verify the SM 86 hot path and the dense/sparse boundary checks."""
from pathlib import Path
import sys

from basalt70 import instructions
from isa103 import compare
from opening58 import B, digest, read
from tiles94 import save as write

NATIVE = Path("build/pairs131/spec150.exe")
BINARY = "3d8e6df74dcc23a683dd72dc74cbebbe4ad5ab21f16d51cf24675293ab54721f"
PROBE = Path("build/pairs131/edge_pairs.exe")
PROBE_HASH = "0db5758eb3fadf62bb9cb4ac7cab3857fab89bb3f9b92a005748da877dec67fc"


def save(name,rows):
    write(131,name,rows)


SHARED = ("attendTileILi4ELb0ELi16ELi1E","combineILb0ELb0E","pairedValuesILi0E")


def probe_rows():
    assert digest(PROBE.read_bytes())==PROBE_HASH
    names = [r["symbol"] for r in read(B/"v131-instructions.csv")
             if any(part in r["symbol"] for part in SHARED)]
    assert len(names)==3
    for name,(count,sha) in sorted(instructions(PROBE,names).items()):
        yield dict(symbol=name,count=count,sha256=sha)


def check():
    old = {r["symbol"]:r for r in read(B/"v128-instructions.csv")}
    new = {r["symbol"]:r for r in read(B/"v131-instructions.csv")}
    probe = {r["symbol"]:r for r in read(B/"v131-probe.csv")}
    assert len(old)==517 and len(new)==518
    for key,row in old.items():
        assert row==new[key],key
    extra, = set(new)-set(old)
    assert "pairedValuesILi0E" in extra
    assert len(probe)==3
    for prefix in SHARED:
        key, = (k for k in probe if prefix in k)
        assert probe[key]==new[key],key
    print("All 517 v128 kernels unchanged and three production kernels matched the probe.")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Optional: export with original build.")
    if sys.argv[1:]:
        save("instructions",list(compare(NATIVE,BINARY)))
        save("probe",list(probe_rows()))
    check()
