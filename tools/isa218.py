"""Only dispatch changes. Compare every engine kernel and all five replay controls."""
from pathlib import Path
import sys

import isa209
from opening58 import B,digest,read

NATIVE = Path("build/combined218/spec150.exe")
BINARY = "930bd3e742475a47aa90f74f0a2eece3dc6c7a519be377f914d52b9b61c807e5"


def check():
    isa209.check()
    current = read(B/"v218-instructions.csv")
    prior = read(B/"v209-instructions.csv")
    assert current==prior and len(current)==587
    controls = read(B/"v216-instructions.csv")
    assert len(controls)==5 and all(r in current for r in controls)
    print("587 unchanged kernels including all five recurrence controls")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Optional export.")
    if sys.argv[1:]:
        assert digest(NATIVE.read_bytes())==BINARY
        isa209.export(218,NATIVE)
    check()
