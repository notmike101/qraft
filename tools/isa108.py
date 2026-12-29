"""Verify the two new kernels against v107 and all existing ones against v105."""
from pathlib import Path
import sys

import isa103
from opening58 import B, read
from tiles94 import save as write

NATIVE = Path("build/lane108/spec150.exe")
BINARY = "e41ddd1266a8b95e970125fba3cb93f04038a74c82b0c54c28118b4339b374c6"
SYMBOLS = ("producerILi4ELb0ELb0E","readerILi4ELb0ELi8E")


def save(name,rows):
    write(108,name,rows)


def check():
    prior = {r["symbol"]:r for r in read(B/"v105-instructions.csv")}
    probe = {r["symbol"]:r for r in read(B/"v107-instructions.csv") if any(k in r["symbol"] for k in SYMBOLS)}
    assert len(prior)==498 and len(probe)==2
    for r in read(B/"v108-instructions.csv"):
        key = r["symbol"]
        assert r==(prior if key in prior else probe).pop(key),key
    assert not prior and not probe
    print("Matched all 498 v105 kernels and both v107 kernels")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("instructions",list(isa103.compare(NATIVE,BINARY)))
    else:
        assert len(sys.argv)==1
    check()
