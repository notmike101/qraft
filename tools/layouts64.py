"""Validate compiled Q8 layout alternatives and all CUDA Graph event samples."""
from collections import Counter
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

from opening58 import B, digest, read
from route64 import save


def export():
    rows = []
    previous = None
    for attempt in range(1,5):
        base = Path(f"results/v64-layout-{attempt}")
        assert not base.with_suffix(".err").read_bytes()
        files = json.loads(base.with_suffix(".hash").read_bytes())
        assert len(files)==4 and all(digest(Path(f["Path"]).read_bytes())==f["Hash"].lower() for f in files)
        assert previous is None or previous==files
        previous = files
        rows.extend(dict(attempt=attempt,**r) for r in read(base.with_suffix(".csv")))
    save("layouts",rows)
    code = []
    for arm,module in enumerate(previous[:3]):
        exe = module["Path"]
        info = subprocess.check_output(["cuobjdump","--dump-resource-usage",exe],text=True)
        (name,regs,stack), = re.findall(r"Function (_Z12zipPositions[^:]+|zip4):\s+REG:(\d+) STACK:(\d+)",info)
        asm = subprocess.check_output(["cuobjdump","--dump-sass","--function",name,exe],text=True)
        lines = re.findall(r"/\*[\da-f]+\*/\s+(.+?)\s*;",asm)
        ops = Counter(op.split()[1 if op.startswith("@") else 0].split(".")[0] for op in lines)
        code.append(dict(arm=arm,binary=module["Hash"].lower(),kernel=name,registers=regs,stack=stack,
                         instructions=len(lines),loads=ops["LDG"],stores=ops["STG"],
                         sha256=digest("\n".join(lines).encode())))
    save("layouts-code",code)


def check():
    code = read(B/"v64-layouts-code.csv")
    assert [r["arm"] for r in code]==list("012")
    assert code[0]["sha256"]==code[1]["sha256"] and code[0]["binary"]==code[1]["binary"]
    for r in code:
        assert (r["registers"],r["stack"],r["loads"],r["stores"])==("14","0","4","1")
        print(r["arm"],r["instructions"],r["sha256"])
    rows = iter(read(B/"v64-layouts.csv"))
    for run in range(1,5):
        for batch in (240,256):
            values = [[],[],[]]
            for p in range(30):
                for i in range(3):
                    arm = ((p+6)//2+(2-i if p%2 else i))%3
                    r = next(rows)
                    assert [int(r[k]) for k in ("attempt","batch","pass","arm","exact")]==[
                        run,batch,p,arm,batch*2048*16]
                    assert 0<float(r["us"])<1000
                    values[arm].append(float(r["us"]))
            times = [median(group) for group in values]
            print(run,batch,"median us",[round(t,5) for t in times],
                  "savings %",[round(100*(1-t/times[0]),4) for t in times[1:]])
    assert next(rows,None) is None


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        export()
    else:
        assert len(sys.argv)==1
    check()
