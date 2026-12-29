"""Match all existing engine kernels and the five v111 Q6_K-path additions."""
from pathlib import Path
import sys

import isa103
from opening58 import B, read
from tiles94 import save as write

NATIVE = Path("build/fold112/spec150.exe")
BINARY = "518be67149fb85a18c8793e3c7e713e1e51d5fc8c069252b5a9e3e88919b70c2"


def save(name,rows):
    write(112,name,rows)


def check():
    prior = {r["symbol"]:r for r in read(B/"v108-instructions.csv")}
    probe = {r["symbol"]:r for r in read(B/"v111-instructions.csv")
             if "storeGrid" in r["symbol"] or "foldedPairILi14E" in r["symbol"]}
    assert len(prior)==500 and len(probe)==5 and not prior.keys() & probe.keys()
    for r in read(B/"v112-instructions.csv"):
        key = r["symbol"]
        assert r==(prior if key in prior else probe).pop(key),key
    assert not prior and not probe
    print("Matched all 500 existing kernels and all five selected v111 kernels")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("instructions",list(isa103.compare(NATIVE,BINARY)))
    else:
        assert len(sys.argv)==1
    check()
