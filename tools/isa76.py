"""Compare machine instructions for every CUDA entry point in the two host planners."""
import sys

from basalt70 import functions, instructions
from opening58 import B, digest, read
import session74
import session76
from sweep76 import save


def fingerprints(build):
    assert digest(build.NATIVE.read_bytes())==build.BINARY
    names = sorted(functions(build.NATIVE))
    assert len(set(names))==len(names)==480
    table = {}
    for i in range(0,len(names),120):
        table.update(instructions(build.NATIVE,names[i:i+120]))
    return table


def compare():
    old = fingerprints(session74)
    new = fingerprints(session76)
    assert old.keys()==new.keys()
    for name in sorted(old):
        yield dict(symbol=name,control_count=old[name][0],candidate_count=new[name][0],
                   control=old[name][1],candidate=new[name][1])


def check():
    rows = read(B/"v76-instructions.csv")
    assert len(rows)==len({r["symbol"] for r in rows})==480
    known = {r["symbol"]:r["engine"] for r in read(B/"v74-instructions.csv")}
    for r in rows:
        assert int(r["control_count"])==int(r["candidate_count"])>0
        assert r["control"]==r["candidate"] and len(r["candidate"])==64,r["symbol"]
        if r["symbol"] in known:
            assert known.pop(r["symbol"])==r["control"]
    assert not known
    print(len(rows),"kernels identical across planners,",sum(int(r["candidate_count"]) for r in rows),
          "static instructions per build")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("instructions",list(compare()))
    else:
        assert len(sys.argv)==1
    check()
