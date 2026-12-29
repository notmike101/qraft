"""Check the generated load instructions against both replay traces."""
from collections import Counter
import re
from statistics import median
import subprocess
import sys

from mix87 import counted
from opening58 import B, read
from reuse97 import SERIES, check as validate
from tiles94 import save


def kernels(v):
    rows = read(B/f"v{v}-replay-isa.csv")
    for n in (2048,4096):
        for arm,policy in enumerate((None,1,2,3) if v==165 else (None,0,2,4)):
            tag = f"productILi{n}ELi{policy}E" if arm else f"zippedPromptILi{n}E"
            row, = (r for r in rows if tag in r["symbol"])
            yield n,arm,row


def disassemble(v):
    names = ",".join(r["symbol"] for _,_,r in kernels(v))
    text = subprocess.check_output(["cuobjdump","-sass","-fun",names,SERIES[v][1]],text=True)
    bodies = {b.split()[0]:b for b in text.split("Function : ")[1:]}
    for n,arm,row in kernels(v):
        body = bodies[row["symbol"]]
        predicate, = re.findall(r"(@!?P\d+) CALL\.REL",body)
        for entry in counted(n,row,body,exit_predicate=predicate):
            yield dict(arm=arm,**entry)


def check(v):
    validate(v)
    profiles = read(B/f"v{v}-compute.csv")
    rows = read(B/f"v{v}-opcodes.csv")
    assert {(int(r["arm"]),int(r["inputs"])) for r in rows}=={(a,n) for a in range(4) for n in (2048,4096)}
    assert len(rows)==len({(r["arm"],r["inputs"],r["region"],r["opcode"]) for r in rows})
    by_width = {}
    for n,arm,kernel in kernels(v):
        ops = Counter()
        for r in rows:
            if (int(r["inputs"]),int(r["arm"]))!=(n,arm):
                continue
            assert r["sha256"]==kernel["sha256"]
            assert int(r["visits"])==dict(init=1,loop=n//512,back=n//512-1,finish=1)[r["region"]]
            assert int(r["executed"])==int(r["static"])*int(r["visits"])>0
            ops[r["opcode"]] += int(r["executed"])
        assert ops["FMUL"]==ops["FFMA"]==2*n
        assert ops["LDG.E.128.CONSTANT"]==n//8 and ops["LDG.E.64"]==n//32
        code, = (k for k in ops if k.startswith("LDG") and k not in ("LDG.E.128.CONSTANT","LDG.E.64"))
        policy = ("LDG.E","LDG.E.STRONG.GPU","LDG.E.EF","LDG.E.NA") if v==165 else (
            "LDG.E","LDG.E","LDG.E.EF","LDG.E.CONSTANT")
        assert code==policy[arm] and ops[code]==n//32
        group = [r for r in profiles if (int(r["inputs"]),int(r["arm"]))==(n,arm)]
        assert len(group)==(6 if n==2048 else 3)
        for r in group:
            assert int(r["inst"])==sum(ops.values())*16*(int(r["outputs"])//4)
            assert int(r["local_ld"])==int(r["local_st"])==0
        by_width[n,arm] = kernel["sha256"]
        print(v,n,arm,code,"inst",sum(ops.values()),"registers, issue %, L2 sectors, long scoreboard %",
              *(round(median(float(r[k]) for r in group),3) for k in
                ("registers","issue_pct","l2_read","long_scoreboard_pct")))
    return by_width


def check_unroll():
    validate(167)
    rows = read(B/"v167-replay-isa.csv")
    profiles = read(B/"v167-compute.csv")
    for n in (2048,4096):
        def kernel(name,mode):
            tag = f"{name}7productILi{n}ELi{mode}E"
            row, = (r for r in rows if tag in r["symbol"])
            return row["sha256"]
        assert kernel("unroll_q8",8)==kernel("byte_q8",5)
        for arm in range(4):
            group = [r for r in profiles if (int(r["arm"]),int(r["inputs"]))==(arm,n)]
            assert all(int(r["local_ld"])==int(r["local_st"])==0 for r in group)
            count, = {int(r["inst"])//(4*int(r["outputs"])) for r in group}
            assert all(int(r["inst"])==count*4*int(r["outputs"]) for r in group)
            print("signed",n,"requested unroll",(4,1,2,8)[arm],"warp instructions",count,
                  "registers / issue % / long scoreboard %",
                  *(median(float(r[k]) for r in group) for k in ("registers","issue_pct","long_scoreboard_pct")))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export needs both local builds.")
    if sys.argv[1:]:
        for version in (165,166):
            save(version,"opcodes",list(disassemble(version)))
    a,b = check(165),check(166)
    for n in (2048,4096):
        assert a[n,0]==b[n,0] and a[n,2]==b[n,2]
        assert b[n,0]!=b[n,1]
    check_unroll()
