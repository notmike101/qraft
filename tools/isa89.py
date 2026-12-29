"""Check all control kernels and the three new mixer kernels."""
import sys

from isa84 import compare
from opening58 import B, read
from session89 import NATIVE, BINARY, save


def reference():
    old = {r["symbol"]:r["sha256"] for r in read(B/"v87-instructions.csv")}
    probe = {r["symbol"]:r["sha256"] for r in read(B/"v88-instructions.csv")}
    return old,probe


def check():
    old,probe = reference()
    rows = read(B/"v89-instructions.csv")
    assert len(rows)==len({r["symbol"] for r in rows})==497
    for r in rows:
        name = r["symbol"]
        assert len(r["sha256"])==64 and int(r["count"])>0
        if name in old:
            assert r["control"]==old.pop(name)==r["sha256"],name
        else:
            assert not r["control"] and "packed_norm" in name
        if name in probe:
            assert r["probe"]==probe.pop(name)==r["sha256"],name
        else:
            assert not r["probe"]
    assert not old and len(probe)==1 and all("normalizeILb1E" in n for n in probe)
    print("All v87 kernels and the v88 packed mixer matched")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("instructions",list(compare(NATIVE,BINARY,reference)))
    else:
        assert len(sys.argv)==1
    check()
