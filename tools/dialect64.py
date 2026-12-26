"""Compare compiled SM 86 code for Qraft CUDA under C++17 and C++20."""
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys

from opening58 import B, digest, read
from route64 import save
from trials64 import BINARY


def usage(exe):
    data = subprocess.check_output(["cuobjdump","--dump-resource-usage",exe],text=True)
    matches = re.findall(r"Function (_Z(?:10routedTile|12zippedPrompt)[^:]+):\s+REG:(\d+) STACK:(\d+)",data)
    return {name:(int(reg),int(stack)) for name,reg,stack in matches
            if 'zippedPrompt' in name or 'Li16ELb1ELb1E' in name}


def inspect(exe, names):
    info = usage(exe)
    rows = []
    for name in names:
        regs,stack = info[name]
        asm = subprocess.check_output(["cuobjdump","--dump-sass","--function",name,exe],text=True)
        code = re.findall(r"/\*[\da-f]+\*/\s+(.+?)\s*;",asm)
        ops = Counter(op.split()[1 if op.startswith("@") else 0].split(".")[0] for op in code)
        assert ops["FFMA"] and ops["LDG"]
        rows.append(dict(kernel=name,regs=regs,stack=stack,inst=len(code),ffma=ops["FFMA"],ldg=ops["LDG"],
                         ldl=ops["LDL"],stl=ops["STL"],sha256=digest("\n".join(code).encode())))
    return rows


def export(root):
    native = Path("build/routes64/spec150.exe")
    assert digest(native.read_bytes())==BINARY
    baseline, candidate = (root/f"std{n}.cubin" for n in (17,20))
    names = sorted(set(usage(baseline)) & set(usage(native)))
    assert set(usage(baseline))==set(usage(candidate)) and len(names)==5
    rows = [dict(build=tag,**r) for tag,path in (("native",native),("cxx17",baseline),("cxx20",candidate))
            for r in inspect(path,names)]
    save("dialect",rows)


def check():
    rows = read(B/"v64-dialect.csv")
    assert len(rows)==15
    for i in range(5):
        triple = rows[i::5]
        assert [r["build"] for r in triple]==["native","cxx17","cxx20"]
        assert len(set(r["kernel"] for r in triple))==1
        assert all({k:v for k,v in r.items() if k!="build"}==
                   {k:v for k,v in triple[0].items() if k!="build"} for r in triple[1:])
        for r in triple:
            assert re.fullmatch("[0-9a-f]{64}",r["sha256"])
            assert 0<int(r["ffma"])<int(r["inst"])
        print(triple[0]["kernel"],"native, 17, 20",
              [(r["regs"],r["stack"],r["inst"],r["sha256"][:12]) for r in triple])


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if len(sys.argv)==3 and sys.argv[1]=="export":
        export(Path(sys.argv[2]))
    else:
        assert len(sys.argv)==1
    check()
