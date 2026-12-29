"""Compare a normal verifier rebuild and the final probe with their references."""
from pathlib import Path
import sys

from basalt70 import functions, instructions
from opening58 import B, digest, read
from stage91 import save


def verify():
    for target,source,all_entries in (("spec150","v89",True),("stage_quads","v91",False)):
        exe = Path(f"build/verify91/{target}.exe")
        keys = {r["symbol"]:(int(r["count"]),r["sha256"]) for r in read(B/f"{source}-instructions.csv")}
        names = sorted(n for n in functions(exe) if all_entries or "RouteGroupsILi1536E" in n)
        assert set(names)==keys.keys() and len(names)==len(keys)
        for i in range(0,len(names),120):
            for symbol,entry in instructions(exe,names[i:i+120]).items():
                assert keys.pop(symbol)==entry,symbol
        assert not keys
        yield dict(target=target,reference=source,binary_sha256=digest(exe.read_bytes()),
                   reference_sha256=digest((B/f"{source}-instructions.csv").read_bytes()),
                   matched=len(names))


def check():
    rows = read(B/"v91-rebuild.csv")
    for r,case in zip(rows,(("spec150","v89",497),("stage_quads","v91",33)),strict=True):
        name,source,count = case
        assert (r["target"],r["reference"],int(r["matched"]))==case
        assert r["reference_sha256"]==digest((B/f"{source}-instructions.csv").read_bytes())
        assert len(r["binary_sha256"])==64
        print(name,count,"matched",source)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("rebuild",list(verify()))
    else:
        assert len(sys.argv)==1
    check()
