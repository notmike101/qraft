"""Check the 505 prior engine kernels and both new folded mixer kernels."""
from pathlib import Path
import sys

import isa103
from opening58 import B, read
from tiles94 import save as write

NATIVE = Path("build/mix114/spec150.exe")
BINARY = "b2cb62e835daaec964157822cddd236ed1e908035f05cc833c527c944038d626"
PROBE = Path("build/mix114/fold_mixer.exe")
PROBE_HASH = "6ddaa581fda94d9c4a778fdb492cd994ebb9dd072a2cd38c46cbac04128f991a"


def save(name,rows):
    write(114,name,rows)


def check():
    prior = {r["symbol"]:r for r in read(B/"v112-instructions.csv")}
    replay = {r["symbol"]:r for r in read(B/"v113-instructions.csv")}
    assert len(prior)==505 and len(replay)==9
    for r in read(B/"v114-probe.csv"):
        assert replay[r["symbol"]]==r
    assert read(B/"v114-probe.csv")==list(replay.values())
    additions = {k:v for k,v in replay.items() if "downActivated" in k or "upCombined" in k}
    assert len(additions)==2 and not prior.keys() & additions.keys()
    for r in read(B/"v114-instructions.csv"):
        k = r["symbol"]
        assert r==(prior if k in prior else additions).pop(k),k
    assert not prior and not additions
    print("Matched all 505 existing engine kernels, two additions and nine probe kernels")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        names = {r["symbol"] for r in read(B/"v113-instructions.csv")}
        save("probe",sorted((r for r in isa103.compare(PROBE,PROBE_HASH) if r["symbol"] in names),
                            key=lambda r:r["symbol"]))
        save("instructions",list(isa103.compare(NATIVE,BINARY)))
    else:
        assert len(sys.argv)==1
    check()
