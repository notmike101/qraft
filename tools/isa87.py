"""The Q6 variant adds one kernel previously screened in v86."""
import sys

from isa84 import compare
from opening58 import B, read
from session87 import NATIVE, BINARY, save


def reference():
    old = {r["symbol"]:r["sha256"] for r in read(B/"v85-instructions.csv")}
    probe = {r["symbol"]:r["sha256"] for r in read(B/"v86-instructions.csv")}
    return old,probe


def check():
    old,probe = reference()
    rows = read(B/"v87-instructions.csv")
    assert len(rows)==len({r["symbol"] for r in rows})==494
    for r in rows:
        name = r["symbol"]
        assert len(r["sha256"])==64 and int(r["count"])>0
        if name in old:
            assert r["control"]==old.pop(name)==r["sha256"],name
        else:
            assert not r["control"] and "projectILi14ELi4ELi16ELi4E" in name
        if name in probe:
            assert r["probe"]==probe.pop(name)==r["sha256"],name
        else:
            assert not r["probe"]
    assert not old and len(probe)==3 and all("downGrid" in n for n in probe)
    print("All v85 kernels and the v86 four-block Q6 kernel matched")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("instructions",list(compare(NATIVE,BINARY,reference)))
    else:
        assert len(sys.argv)==1
    check()
