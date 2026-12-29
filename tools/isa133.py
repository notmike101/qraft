"""Verify the SM 86 hot path and the dense/sparse boundary checks."""
from pathlib import Path
import sys

from basalt70 import instructions
from isa103 import compare
from opening58 import B, digest, read
from tiles94 import save as write

NATIVE = Path("build/quads133/spec150.exe")
BINARY = "e8055153d65d43e03c26311ef7e0417ccb42c66a0ba27234db4c8bc0d1892bbe"
PROBE = Path("build/quads133/edge_quads.exe")
PROBE_HASH = "4b1bc9b55c38940c48a9ddf52d5aa71f46c12baa122ddf59e247967717ea2c62"


def save(name,rows):
    write(133,name,rows)


SHARED = ("attendTileILi4ELb0ELi16ELi1E","combineILb0ELb0E","quadValuesILi0E")


def probe_rows():
    assert digest(PROBE.read_bytes())==PROBE_HASH
    names = [r["symbol"] for r in read(B/"v133-instructions.csv")
             if any(part in r["symbol"] for part in SHARED)]
    assert len(names)==3
    for name,(count,sha) in sorted(instructions(PROBE,names).items()):
        yield dict(symbol=name,count=count,sha256=sha)


def check():
    old = {r["symbol"]:r for r in read(B/"v131-instructions.csv")}
    new = {r["symbol"]:r for r in read(B/"v133-instructions.csv")}
    probe = {r["symbol"]:r for r in read(B/"v133-probe.csv")}
    assert len(old)==518 and len(new)==519
    for key,row in old.items():
        assert row==new[key],key
    extra, = set(new)-set(old)
    assert "quadValuesILi0E" in extra
    assert len(probe)==3
    for prefix in SHARED:
        key, = (k for k in probe if prefix in k)
        assert probe[key]==new[key],key
    print("All 518 v131 kernels unchanged and three production kernels matched the probe.")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Optional: export with original build.")
    if sys.argv[1:]:
        save("instructions",list(compare(NATIVE,BINARY)))
        save("probe",list(probe_rows()))
    check()
