"""Tail scheduling must leave all compiled device instructions unchanged."""
from pathlib import Path
import sys

import isa209
import isa220
from opening58 import B,digest,read

NATIVE = Path("build/tail222/spec150.exe")
BINARY = "386c480c9a107312ae1786077d1fd2134a41fdf2dbe9f27a5d3e140c8e2b1ac6"


def check():
    isa220.check()
    rows = read(B/"v222-instructions.csv")
    assert rows==read(B/"v220-instructions.csv")
    print(len(rows),"unchanged kernel fingerprints")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Optional export.")
    if sys.argv[1:]:
        assert digest(NATIVE.read_bytes())==BINARY
        isa209.export(222,NATIVE)
    check()
