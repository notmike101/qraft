"""Capture real gate rows and packed slots on the v161 review for offline testing."""
import json
from pathlib import Path
import subprocess
import sys

from issue90 import review_turns
from opening58 import B, digest, read
from session59 import idle
import session161
from tiles94 import save

ROOT = Path("results/gates170")
EXE = Path("build/gate170/capture_gate.exe")
SHA = "8b3bb0003ad0428532438e4078ee1a4f74751b55332ad287692a4c03c06cb6a8"


def options():
    args = session161.options()
    assert args==json.loads(session161.BASE.with_suffix(".args").read_bytes())
    return [arg.replace(str(session161.BASE),str(ROOT/"audit")) for arg in args]


def capture():
    assert digest(EXE.read_bytes())==SHA
    args = options()
    idle()
    ROOT.mkdir()
    (ROOT/"args.json").write_text(json.dumps(args))
    (ROOT/"sha").write_text(SHA)
    with (ROOT/"review.log").open("xb") as out:
        subprocess.run([EXE,*args],input=b"next\n"*3,stdout=out,stderr=subprocess.STDOUT,check=True)


def cases():
    trace = read(B/"v147-targets.csv")
    for t in range(4):
        for w in (1,2):
            rounds = [r for r in trace if int(r["turn"])==t]
            step = next(i for i,r in enumerate(rounds) if i>=100 and int(r["width"])==w)
            yield t,w,step


def samples():
    import hashlib
    import struct
    for t,w,step in cases():
        path = ROOT/f"{t}-{w}.bin"
        with path.open("rb") as src:
            assert struct.unpack("<i",src.read(4))==(step,)
            for l in range(40):
                sha = hashlib.sha256()
                def take(n):
                    b = src.read(n)
                    assert len(b)==n
                    sha.update(b)
                    return b
                gate,slots = struct.unpack("<ii",take(8))
                assert gate in (589824,720896) and 0<slots<=256
                ids,peers = [],[]
                for _ in range(w):
                    take((2048+4608)*4)
                    ids.extend(struct.unpack("<8i",take(32)))
                    peers.extend(struct.unpack("<8i",take(32)))
                assert all(0<=i<slots for i in ids)
                if w==1:
                    assert peers==[-1]*8
                    peers = list(range(8))
                active = set()
                for i,j in enumerate(peers):
                    if j<0:
                        continue
                    assert j<8*w and ids[i]==ids[j] and not active.intersection((i,j))
                    active.update((i,j))
                take(2*512*2176)
                for _ in set(ids):
                    take(2*gate)
                yield dict(turn=t,width=w,step=step,layer=l,gate=gate,slots=slots,
                           unique=len(set(ids)),hot=len(active),pairs=sum(j>=0 and i!=j for i,j in enumerate(peers)),
                           sha256=sha.hexdigest())
            assert not src.read(1)


def export():
    assert (ROOT/"sha").read_text()==digest(EXE.read_bytes())==SHA
    assert json.loads((ROOT/"args.json").read_bytes())==options()
    for suffix in (".csv",".bin"):
        assert (ROOT/("audit"+suffix)).read_bytes()==session161.BASE.with_suffix(suffix).read_bytes()
    log = ROOT/"review.log"
    lines = log.read_bytes().decode(errors="replace").splitlines()
    assert "eight_chunks=1" in lines and "stream_narrow=1" in lines
    save(170,"turns",review_turns(log,lines))
    save(170,"checks",[dict(item=k,sha256=digest(path.read_bytes()),size=path.stat().st_size)
                       for k,path in (("engine",EXE),("routes",ROOT/"audit.bin"),("draws",ROOT/"audit.csv"))])
    save(170,"samples",list(samples()))


def check():
    checks = read(B/"v170-checks.csv")
    assert checks[0]["sha256"]==SHA and checks[1:]==read(B/"v161-checks.csv")[1:]
    for r,ref in zip(read(B/"v170-turns.csv"),read(B/"v158-turns.csv"),strict=True):
        assert int(r["free"])>=640*2**20 and all(r[k]==v for k,v in ref.items() if k!="free")
    rows = read(B/"v170-samples.csv")
    assert len(rows)==len({r["sha256"] for r in rows})==320
    expected = ((t,w,s,l) for t,w,s in cases() for l in range(40))
    for (t,w,s,l),r in zip(expected,rows,strict=True):
        assert tuple(int(r[k]) for k in ("turn","width","step","layer"))==(t,w,s,l)
        assert int(r["gate"]) in (589824,720896) and 0<int(r["slots"])<=256
        u,h,p = (int(r[k]) for k in ("unique","hot","pairs"))
        assert 8<=u<=8*w and 0<=2*p<=h<=8*w and h-p<=u and p<=8*w-u
        assert w==2 or (h,u,p)==(8,8,0)
    print(len(rows),"gate samples,",sum(int(r["hot"]) for r in rows),"main stream routed rows")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["capture"],["export"]):
        raise SystemExit("Use assertions. Capture requires the original v161 inputs.")
    if sys.argv[1:]==["capture"]:
        capture()
    else:
        if sys.argv[1:]:
            export()
        check()
