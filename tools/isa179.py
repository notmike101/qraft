"""Require v161 GPU code for the control and v178 code for folded Q8."""
from pathlib import Path
import sys

from isa103 import compare
from opening58 import B, read
from tiles94 import save

NATIVE = Path("build/parity179/spec150.exe")
BINARY = "d74f64ef739c39c68818f457e7bd247d440401e85e81eb6d76cdddf471e6f9bb"


def check():
    rows = read(B/"v179-instructions.csv")
    current = {r["symbol"]:r for r in rows}
    assert len(rows)==len(current)
    for row in read(B/"v161-instructions.csv"):
        assert current.pop(row["symbol"])==row,row["symbol"]
    new = [r for r in read(B/"v178-replay-isa.csv")
           if "signedFold" in r["symbol"] or "prompt_fold4pack" in r["symbol"]]
    assert len(new)==len(current)==4,current.keys()
    for row in new:
        kernel = current.pop(row["symbol"])
        assert all(kernel[k]==row[k] for k in ("count","sha256")),row["symbol"]
    print("All existing kernels and both pack/product pairs match the controls.")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export needs the v179 executable.")
    if sys.argv[1:]:
        save(179,"instructions",list(compare(NATIVE,BINARY)))
    check()
