"""Check the exact Q8 conversion instruction mix against all 36 Compute launches."""
from collections import Counter
import subprocess
import sys

from mix87 import counted
from opening58 import B, read
from tiles94 import save


def kernels(version):
    data = read(B/f"v{version}-replay-isa.csv")
    for n in (2048,4096):
        for arm in range(4):
            key = f"productILi{n}ELi{arm+3*(version-140)}E" if arm else f"zippedPromptILi{n}E"
            row, = (r for r in data if key in r["symbol"])
            yield n,arm,row


def disassemble(version):
    from reuse97 import SERIES
    _,exe,_ = SERIES[version]
    names = ",".join(r["symbol"] for _,_,r in kernels(version))
    text = subprocess.check_output(["cuobjdump","-sass","-fun",names,exe],text=True)
    bodies = {s.split()[0]:s for s in text.split("Function : ")[1:]}
    for n,arm,r in kernels(version):
        pred = "@P0" if arm else "@!P0"
        for entry in counted(n,r,bodies[r["symbol"]],scale_only=(version,arm)!=(140,3),exit_predicate=pred):
            yield dict(arm=arm,**entry)


def check(version,rows):
    profiles = read(B/f"v{version}-compute.csv")
    assert len(profiles)==36
    assert len(rows)==len({(r["inputs"],r["arm"],r["region"],r["opcode"]) for r in rows})
    for n,arm,r in kernels(version):
        current = [s for s in rows if int(s["inputs"])==n and int(s["arm"])==arm]
        ops = Counter()
        for s in current:
            assert s["sha256"]==r["sha256"]
            assert int(s["visits"])==dict(init=1,loop=n//512,back=n//512-1,finish=1)[s["region"]]
            assert int(s["executed"])==int(s["static"])*int(s["visits"])>0
            ops[s["opcode"]]+=int(s["executed"])
        count = sum(ops.values())
        assert ops["FMUL"]==ops["FFMA"]==64*n//32
        samples = [s for s in profiles if (int(s["inputs"]),int(s["arm"]))==(n,arm)]
        assert len(samples)==(6 if n==2048 else 3)
        for s in samples:
            assert int(s["inst"])==count*16*(int(s["outputs"])//4)
        print(n,arm,"warp instructions, FMUL, FFMA, PRMT, I2F, half adds",count,
              ops["FMUL"],ops["FFMA"],ops["PRMT"],
              *(sum(v for k,v in ops.items() if k.startswith(tag)) for tag in ("I2F","HADD2")))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export","140"],["export","141"]):
        raise SystemExit("Enable assertions. Export needs the corresponding executable.")
    if sys.argv[1:]:
        v = int(sys.argv[2])
        data = list(disassemble(v))
        check(v,data)
        save(v,"opcodes",data)
    else:
        for v in (140,141):
            check(v,read(B/f"v{v}-opcodes.csv"))
