"""Verify the frozen GPU instruction set before a scheduling-only experiment."""
from pathlib import Path
import sys

import isa103
from tiles94 import save as write

NATIVE = Path("build/taps105/spec150.exe")
BINARY = "520b8c12d7682fbb093d2f17cbd512c8217e4ebababb64fd12feda315cb9bf5a"


def save(name,rows):
    write(105,name,rows)


def check():
    isa103.check(105)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("instructions",list(isa103.compare(NATIVE,BINARY)))
    else:
        assert len(sys.argv)==1
    check()
