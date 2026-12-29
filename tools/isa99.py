"""Verify the disabled control and the four-key prefill candidate against the replay."""
from pathlib import Path
import sys

from isa84 import compare
from opening58 import B, read
from tiles94 import save as write

NATIVE = Path("build/quad99/spec150.exe")
BINARY = "ee84961ca46263ed05d275ee673f553c67b6e62ecc70adfe062d576492cc40c3"
CANDIDATE = "indexPanelILi16ELi4ELi2ELi0ELi1E"


def save(name,rows):
    write(99,name,rows)


def reference():
    prior = {r["symbol"]:r["sha256"] for r in read(B/"v89-instructions.csv")}
    probe = {r["symbol"]:r["sha256"] for r in read(B/"v98-replay-isa.csv")}
    return prior,probe


def check():
    prior,probe = reference()
    assert len(prior)==497 and len(probe)==5
    rows = read(B/"v99-instructions.csv")
    assert len(rows)==len({r["symbol"] for r in rows})==498
    for r in rows:
        name = r["symbol"]
        assert int(r["count"])>0 and len(r["sha256"])==64
        if name in prior:
            assert r["control"]==prior.pop(name)==r["sha256"],name
        else:
            assert CANDIDATE in name and not r["control"] and name in probe
        if name in probe:
            assert r["probe"]==probe.pop(name)==r["sha256"],name
        else:
            assert not r["probe"]
    assert not prior and len(probe)==2 and all("indexPanel" in k for k in probe)
    print("Matched 497 v89 kernels and the four-key v98 scorer")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("instructions",list(compare(NATIVE,BINARY,reference)))
    else:
        assert len(sys.argv)==1
    check()