"""Verify production kernels against both the eight-chunk engine and ten-chunk strip."""
from pathlib import Path
import sys

from isa103 import compare
from opening58 import B, read
from tiles94 import save as write

NATIVE = Path("build/ten154/spec150.exe")
BINARY = "3d9cbddf358598aab906b4c1a0b4e2ee549f1ec14e15578a6c72b9b291e4204d"


def save(name,rows):
    write(154,name,rows)


def check():
    engine,strip,current = ({r["symbol"]:r for r in read(B/name)} for name in
                            ("v147-instructions.csv","v153-instructions.csv","v154-instructions.csv"))
    assert len(engine)==543 and len(strip)==536 and len(current)==562
    for reference in (engine,strip):
        for key,row in reference.items():
            assert row==current[key],key
    assert set(current)==set(engine)|set(strip)
    print("All 543 existing kernels and the 19 additions match v147 and v153.")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Use assertions. Export needs the original v154 executable.")
    if sys.argv[1:]:
        save("instructions",list(compare(NATIVE,BINARY)))
    check()
