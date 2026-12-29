"""The v103 scheduling change should produce identical GPU instructions to v99."""
from pathlib import Path
import sys

from basalt70 import functions, instructions
from opening58 import B, digest, read
from tiles94 import save as write

NATIVE = Path("build/select103/spec150.exe")
BINARY = "bd2e3e036932e8dbf2bff649be12cc85e166de596d17a5a8ec7055a6560494bf"


def save(name,rows):
    write(103,name,rows)


def compare(native=NATIVE,binary=BINARY):
    assert digest(native.read_bytes())==binary
    names = sorted(functions(native))
    for i in range(0,len(names),120):
        for name,(count,sha) in sorted(instructions(native,names[i:i+120]).items()):
            yield dict(symbol=name,count=count,sha256=sha)


def check(version=103):
    prior = {r["symbol"]:(r["count"],r["sha256"]) for r in read(B/"v99-instructions.csv")}
    assert len(prior)==498
    for r in read(B/f"v{version}-instructions.csv"):
        assert prior.pop(r["symbol"])==(r["count"],r["sha256"]),r["symbol"]
    assert not prior
    print("All 498 kernels matched v99")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("instructions",list(compare()))
    else:
        assert len(sys.argv)==1
    check()
