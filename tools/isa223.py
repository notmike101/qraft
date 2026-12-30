"""Retain all existing device instructions when adding the joined draft option."""
from pathlib import Path
import sys

import isa209
import isa220
from opening58 import B,digest,read

NATIVE = Path("build/join223/spec150.exe")
BINARY = "371b7c085d2bc6875e6191957120485495b402b712090001766f1739057b5cc0"


def check():
    isa220.check()
    rows = read(B/"v223-instructions.csv")
    control = read(B/"v222-instructions.csv")
    added = [r for r in rows if r not in control]
    assert len(added)==4,[r["symbol"] for r in added[:10]]
    assert sum("joinedRms" in r["symbol"] for r in added)==2
    assert sum("joinedRotate" in r["symbol"] for r in added)==2
    assert [r for r in rows if r not in added]==control
    print(len(control),"unchanged kernel fingerprints, four additions")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Optional export.")
    if sys.argv[1:]:
        assert digest(NATIVE.read_bytes())==BINARY
        isa209.export(223,NATIVE)
    check()
