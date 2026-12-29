"""Require exact existing SM86 code and match the three new kernels to the v160 replay."""
from pathlib import Path
import sys

from isa103 import compare
from opening58 import B, read
from tiles94 import save as write

NATIVE = Path("build/stream161/spec150.exe")
BINARY = "39dfbf85fd2a8c4c4ddc72b697f6fbbb1a3dc98ddc823bcd6945e51a2b1dc299"


def save(name,rows):
    write(161,name,rows)


def check():
    current = {r["symbol"]:r for r in read(B/"v161-instructions.csv")}
    for r in read(B/"v154-instructions.csv"):
        assert current.pop(r["symbol"])==r,r["symbol"]
    assert len(current)==3
    # The test instantiates the templates in its anonymous namespace.
    for pattern in ("streamPairILi2ELb0E","streamPairILi2ELb1E","streamGdnILi2E"):
        test, = (r for r in read(B/"v160-instructions.csv") if pattern in r["symbol"])
        live, = (r for k,r in current.items() if pattern in k)
        assert all(test[k]==live[k] for k in ("count","sha256")),pattern
    print("All 562 original kernels and three streaming loads match their controls.")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export needs the original v161 executable.")
    if sys.argv[1:]:
        save("instructions",list(compare(NATIVE,BINARY)))
    check()
