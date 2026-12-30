"""Verify that adding the four staged producers preserves all control code."""
from pathlib import Path
import sys

import isa209
import isa218
from opening58 import B,digest,read

NATIVE = Path("build/staged220/spec150.exe")
BINARY = "1fc1734f1007e1ade5e27d3ec40595721a908dff866b607fc738ded838b9e922"


def check():
    isa218.check()
    current = read(B/"v220-instructions.csv")
    prior = read(B/"v218-instructions.csv")
    names = ("stagedRms","stagedConv","stagedGate","normRotate")
    assert len(current)==len(prior)+len(names)
    added = [r for r in current if r not in prior]
    assert len(added)==4,added[:8]
    assert all(sum(k in r["symbol"] for r in added)==1 for k in names)
    assert [r for r in current if r not in added]==prior
    print("All control kernels unchanged, four new producers")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Optional export.")
    if sys.argv[1:]:
        assert digest(NATIVE.read_bytes())==BINARY
        isa209.export(220,NATIVE)
    check()
