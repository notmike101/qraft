"""Match every existing SM 86 kernel plus the revised three-tile gate."""
from pathlib import Path
import sys

from basalt70 import instructions
from isa103 import compare
from opening58 import B, digest, read
from tiles94 import save as write

NATIVE = Path("build/gate121/spec150.exe")
BINARY = "40547257c156370f172fe15bd0cdc721d6ca3963b8772bb32e55598e6f8b3414"
PROBE = Path("build/gate121/relaxed_gate.exe")
PROBE_HASH = "b98a3c93148155960d7598ecda0beee38d32acf6c0c7855eeef13aa49995c067"


def save(name,rows):
    write(121,name,rows)


def check():
    prior = {r["symbol"]:r for r in read(B/"v117-instructions.csv")}
    replay = read(B/"v120-instructions.csv")
    assert len(prior)==508 and len(replay)==37 and replay==read(B/"v121-probe.csv")
    for r in replay:
        assert prior.setdefault(r["symbol"],r)==r
    assert len(prior)==515
    for r in read(B/"v121-instructions.csv"):
        assert r==prior.pop(r["symbol"]),r["symbol"]
    assert not prior
    print("Matched 508 previous kernels, all seven additions and the 37 probe kernels")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        assert digest(PROBE.read_bytes())==PROBE_HASH
        names = [r["symbol"] for r in read(B/"v120-instructions.csv")]
        save("probe",[dict(symbol=k,count=n,sha256=sha)
                      for k,(n,sha) in sorted(instructions(PROBE,names).items())])
        save("instructions",list(compare(NATIVE,BINARY)))
    else:
        assert len(sys.argv)==1
    check()
