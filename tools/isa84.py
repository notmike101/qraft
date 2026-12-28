"""Compare the complete routed stage in the candidate and the original probe."""
import sys

from basalt70 import functions, instructions
from opening58 import B, digest, read
from session84 import NATIVE, BINARY, save


def expected():
    control = {r["symbol"]:r["sha256"] for r in read(B/"v82-instructions.csv")}
    tested = {r["symbol"]:r["sha256"] for r in read(B/"v83-instructions.csv")}
    return control,tested


def compare(native=NATIVE,binary=BINARY,reference=expected):
    assert digest(native.read_bytes())==binary
    control,tested = reference()
    names = sorted(functions(native))
    assert control.keys() < set(names) and set(names)-control.keys() <= tested.keys()
    for i in range(0,len(names),120):
        entries = instructions(native,names[i:i+120])
        for name in sorted(entries):
            count,sha = entries[name]
            yield dict(symbol=name,count=count,sha256=sha,control=control.get(name,""),probe=tested.get(name,""))


def check(version=84):
    control,tested = expected()
    data = read(B/f"v{version}-instructions.csv")
    assert len(data)==len({r["symbol"] for r in data})==493
    live = 0
    for r in data:
        name = r["symbol"]
        assert int(r["count"])>0 and len(r["sha256"])==64
        if name in control:
            assert r["control"]==control.pop(name)==r["sha256"],name
        else:
            assert not r["control"] and "quad_routes" in name
            live += 1
        if name in tested:
            assert r["probe"]==tested.pop(name)==r["sha256"],name
        else:
            assert not r["probe"]
    assert live==5 and not control and len(tested)==8
    print("488 existing and five new CUDA entries checked against prior builds")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("instructions",list(compare()))
    else:
        assert len(sys.argv)==1
    check()
