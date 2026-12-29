"""Count the executed SM86 instruction mix for the three large Q8 products.

Reconstruct only the observed straight-line body and counted loop. Reject
other control flow or a binary that disagrees with the profiled instruction
hashes. An instruction count is not a cycle or wall-time estimate.
"""
from collections import Counter
import re
import subprocess
import sys

from opening58 import B, digest, read
from session87 import NATIVE, BINARY, save

SHAPES = {"gdn":(2048,12288),"qsa":(2048,8192),"out":(4096,2048)}


def entry(n):
    key = f"zippedPromptILi{n}ELi4ELi4ELi16ELi4ELi3ELb0ELi128ELb0E"
    live, = [r for r in read(B/"v87-instructions.csv") if key in r["symbol"]]
    measured, = [r for r in read(B/"v80-instructions.csv") if r["symbol"]==live["symbol"]]
    assert live["sha256"]==measured["sha256"]==measured["reference"]
    return live


def disassemble(n):
    live = entry(n)
    text = subprocess.check_output(["cuobjdump","-sass","-fun",live["symbol"],NATIVE],text=True)
    body, = text.split("Function : ")[1:]
    yield from counted(n,live,body)


def counted(n,live,body,*,scale_only=True,exit_predicate="@!P0"):
    binary = b"".join(bytes.fromhex(s) for s in re.findall(r"/\* 0x([0-9a-fA-F]{16}) \*/",body))
    assert digest(binary)==live["sha256"]
    ins = {int(a,16):b.strip() for a,b in re.findall(r"/\*([0-9a-f]+)\*/\s*([^\n;]+);",body)}
    assert list(ins)==list(range(0,int(live["count"])*16,16))
    exit_pc, = [pc for pc,op in ins.items() if op=="EXIT"]
    back, = [pc for pc,op in ins.items() if pc<exit_pc and op.startswith("BRA ")]
    start = int(ins[back].split()[1],16)
    assert start<back and ins[back-16]==f"{exit_predicate} CALL.REL.NOINC {hex(back+16)}"
    assert all(pc==back-16 or not op.startswith("@") for pc,op in ins.items())
    if scale_only:
        assert all(re.fullmatch(r"HADD2\.F32 R\d+, -RZ, R\d+\.H[01]_H[01]",op)
                   for op in ins.values() if op.startswith("HADD2"))
    regions = (("init",0,start,1),("loop",start,back,n//512),
               ("back",back,back+16,n//512-1),("finish",back+16,exit_pc+16,1))
    for region,first,last,count in regions:
        ops = Counter(ins[pc].removeprefix(exit_predicate+" ").split()[0] for pc in range(first,last,16))
        for op,static in sorted(ops.items()):
            yield dict(inputs=n,region=region,opcode=op,static=static,visits=count,
                       executed=static*count,sha256=live["sha256"])


def calculate(data):
    captures = read(B/"v80-compute.csv")
    timing = read(B/"v87-products.csv")
    for key,(n,m) in SHAPES.items():
        ins = Counter()
        for r in data:
            if int(r["inputs"])==n:
                ins[r["opcode"]]+=int(r["executed"])
        warps = 256//16*(m//4)
        samples = [r for r in captures if r["projection"]==key and
                   r["kernel"]=="zippedPrompt" and r["arm"]=="0"]
        count = sum(ins.values())
        assert samples and all(int(s["inst"])==count*warps for s in samples)
        assert ins["FMUL"]==ins["FFMA"]==16*4*n//32
        assert ins["HADD2.F32"]==ins["I2F.S8"]+ins["I2F.S16"]==4*n//32
        rows = [r for r in timing if int(r["inputs"])==n and int(r["outputs"])==m]
        assert len(rows)==3 and all(int(r["rows"])==256*int(r["calls"]) for r in rows)
        yield dict(projection=key,inputs=n,outputs=m,calls=sum(int(r["calls"]) for r in rows),
                   summed_ns=sum(int(r["elapsed_ns"]) for r in rows),captures=len(samples),
                   warp_instructions=count,warps_per_grid=warps,grid_instructions=count*warps,
                   fmul=ins["FMUL"],ffma=ins["FFMA"],scale_convert=ins["HADD2.F32"],
                   code_convert=ins["I2F.S8"]+ins["I2F.S16"],scale_load=ins["LDG.E.64"])


def check():
    data = read(B/"v87-opcodes.csv")
    assert {int(r["inputs"]) for r in data}=={2048,4096}
    assert len(data)==len({(r["inputs"],r["region"],r["opcode"]) for r in data})
    for n in (2048,4096):
        live = entry(n)
        group = [r for r in data if int(r["inputs"])==n]
        assert sum(int(r["static"]) for r in group)==int(live["count"])-14
        for r in group:
            assert r["sha256"]==live["sha256"]
            assert int(r["visits"])==dict(init=1,loop=n//512,back=n//512-1,finish=1)[r["region"]]
            assert int(r["executed"])==int(r["visits"])*int(r["static"])>0
    rows = list(calculate(data))
    assert [{k:str(v) for k,v in r.items()} for r in rows]==read(B/"v87-mix.csv")
    for r in rows:
        print(r["projection"],r["warp_instructions"],"percent multiply+FMA, scale conversion",
              *(round(100*x/r["warp_instructions"],3) for x in (r["fmul"]+r["ffma"],r["scale_convert"])))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        assert digest(NATIVE.read_bytes())==BINARY
        data = [r for n in (2048,4096) for r in disassemble(n)]
        measures = list(calculate(data))
        save("opcodes",data)
        save("mix",measures)
    else:
        assert len(sys.argv)==1
    check()
