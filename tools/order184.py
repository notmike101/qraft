"""Check static memory issue order without treating instruction positions as time."""
import re
import subprocess
import sys

from linked184 import B, BUILDS, Path, digest, read, save


def inspect(v):
    exe,sha = BUILDS[v]
    path = Path(f"build/parity179/{exe}.exe")
    assert digest(path.read_bytes())==sha
    names = [r["symbol"] for r in read(B/f"v{v}-instructions.csv")
             if re.match(r"_ZN11linked_gate(6linked|9pipelined)I",r["symbol"])]
    assert len(names)==4
    text = subprocess.check_output(["cuobjdump","-sass","-fun",",".join(names),path],text=True)
    parts = {p.split()[0]:p for p in text.split("Function : ")[1:]}
    assert set(parts)==set(names)
    for name in names:
        gate,flag = re.search(r"ILi(1[23])ELb([01])E",name).groups()
        code = [line.split("*/")[1].split("/*")[0].strip() for line in parts[name].splitlines()
                if re.search(r"/\*[0-9a-f]+\*/",line)]
        markers = [i for i,s in enumerate(code) if "BAR.SYNC" in s]
        assert len(markers)==int(v==185 or int(flag)==1)
        barrier = markers[0] if markers else -1
        loads = [i for i,s in enumerate(code) if "LDG.E.128" in s]
        shared = [i for i,s in enumerate(code) if "STS." in s]
        yield dict(version=v,gate=int(gate)-8,arm=int(flag)+1,barrier=barrier,
                   wide_loads=len(loads),wide_before=sum(i<barrier for i in loads),
                   first_after=min(i for i in loads if i>barrier),
                   stores_before=sum(i<barrier for i in shared),
                   stores_after=sum(i>barrier for i in shared))


def check():
    rows = read(B/"v185-issue.csv")
    assert len(rows)==8
    for i,r in enumerate(rows):
        v,gate,arm = 184+i//4,4+i//2%2,1+i%2
        assert [int(r[k]) for k in ("version","gate","arm")]==[v,gate,arm]
        at = int(r["barrier"])
        assert (at<0)==(v==184 and arm==1)
        assert int(r["first_after"])>at and int(r["wide_loads"])>int(r["wide_before"])
        if v==184 and arm==2:
            assert int(r["wide_before"])==2 and int(r["stores_before"])==8
        if v==185:
            assert int(r["wide_before"])==(18 if arm==1 else 12)
            assert int(r["stores_before"])==8 and int(r["stores_after"])==(0 if arm==1 else 8)
        print(v,gate,arm,"barrier, preceding 128-bit global loads, shared writes before/after",
              at,r["wide_before"],r["stores_before"],r["stores_after"])


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Use assertions. Export requires both archived executables.")
    if sys.argv[1:]:
        save(185,"issue",[r for v in (184,185) for r in inspect(v)])
    check()
