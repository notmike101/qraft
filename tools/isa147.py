"""Verify production kernels against both the six-chunk engine and eight-chunk strip."""
from pathlib import Path
import sys

from isa103 import compare
from opening58 import B, read
from tiles94 import save as write

NATIVE = Path("build/eight147/spec150.exe")
BINARY = "9ae10d17b970a1e9c7e9ace2faed82f8913ddf51fef585d3d605a6f9aab42c14"


def save(name,rows):
    write(147,name,rows)


def check():
    engine,strip,current = ({r["symbol"]:r for r in read(B/name)} for name in
                            ("v146-engine.csv","v146-strip-isa.csv","v147-instructions.csv"))
    assert len(engine)==524 and len(strip)==517 and len(current)==543
    for reference in (engine,strip):
        for key,row in reference.items():
            assert row==current[key],key
    assert set(current)==set(engine)|set(strip)
    print("All 524 existing kernels and the 19 additions match v146.")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Use assertions. Export needs the original v147 executable.")
    if sys.argv[1:]:
        save("instructions",list(compare(NATIVE,BINARY)))
    check()
