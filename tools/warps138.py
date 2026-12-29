"""Reconcile gate launch bounds, static local instructions and CUDA occupancy on SM 86."""
from pathlib import Path
import re
import subprocess
import sys

from basalt70 import functions, instructions
from opening58 import B, digest, read
from tiles94 import save

NATIVE = Path("build/warps138/gate_residency.exe")
BINARY = "4b0c58d988e76543e27a65d046b32d9dea431fa8a184557936b911655d3bcf36"
SHAPES = ((128,2),(128,3),(64,4),(64,5),(32,8),(32,9))


def pattern(bits,threads,blocks):
    if threads==128:
        return f"gateGridILi{bits+8}ELi4ELi32ELi{blocks}ELi1E"
    return f"smallGateILi{bits+8}ELi{threads}ELi{blocks}E"


def collect():
    assert digest(NATIVE.read_bytes())==BINARY
    rows = read(Path("results/v138-gate.csv"))
    symbols = functions(NATIVE)
    names = []
    for row in rows:
        key = pattern(*(int(row[c]) for c in ("bits","threads","requested_blocks")))
        name, = (s for s in symbols if key in s)
        names.append(name)
    ins = instructions(NATIVE,names)
    sass = subprocess.check_output(["cuobjdump","-sass","-fun",",".join(names),NATIVE],text=True)
    parts = {chunk.split()[0]:chunk for chunk in sass.split("Function : ")[1:]}
    for row,name in zip(rows,names,strict=True):
        count,sha = ins[name]
        loads,stores = (len(re.findall(r"\b"+op+r"\b",parts[name])) for op in ("LDL","STL"))
        yield dict(**row,ldl=loads,stl=stores,symbol=name,count=count,sha256=sha)


def check(data):
    ref = {r["symbol"]:r for r in read(B/"v137-instructions.csv")}
    for r,(bits,threads,blocks) in zip(data,[(b,t,n) for b in (4,5) for t,n in SHAPES],strict=True):
        assert [int(r[c]) for c in ("bits","threads","requested_blocks")]==[bits,threads,blocks]
        assert pattern(bits,threads,blocks) in r["symbol"]
        assert int(r["grid_x"])*threads//32==256
        warps = int(r["resident_blocks"])*threads//32
        assert int(r["resident_warps"])==warps and 0<warps<=48
        assert 0<int(r["registers"])<=255 and int(r["shared_bytes"])==0
        assert int(r["count"])>0 and re.fullmatch("[0-9a-f]{64}",r["sha256"])
        if (threads,blocks)==(128,2):
            assert all(str(r[k])==ref[r["symbol"]][k] for k in ("count","sha256"))
        print(bits,threads,blocks,"registers, resident warps, local bytes, LDL, STL",
              r["registers"],warps,r["local_bytes"],r["ldl"],r["stl"])


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Run with assertions enabled and optionally export the local screen")
    if sys.argv[1:]:
        data = list(collect())
        check(data)
        save(138,"gate",data)
    else:
        check(read(B/"v138-gate.csv"))
