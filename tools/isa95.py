"""Rebuild check for the production verifier and the original signed-index probe."""
from pathlib import Path
import sys

from basalt70 import functions, instructions
from opening58 import B, digest, read
from tiles94 import save


def verify():
    for target,source in (("spec150","v89"),("query_tiles","v94")):
        exe = Path(f"build/verify95/{target}.exe")
        def key(n):
            # NVCC encodes the translation unit in anonymous namespace symbols.
            return "nearby"+n.split("nearby",1)[1] if "nearbyILi" in n else n
        prior = {key(r["symbol"]):(int(r["count"]),r["sha256"]) for r in read(B/f"{source}-instructions.csv")}
        names = sorted(n for n in functions(exe) if target=="spec150" or key(n) in prior)
        assert set(map(key,names))==prior.keys() and len(names)==len(prior)
        for i in range(0,len(names),120):
            for symbol,entry in instructions(exe,names[i:i+120]).items():
                assert prior.pop(key(symbol))==entry,symbol
        assert not prior
        yield dict(target=target,reference=source,binary_sha256=digest(exe.read_bytes()),
                   reference_sha256=digest((B/f"{source}-instructions.csv").read_bytes()),
                   matched=len(names))


def check():
    rows = read(B/"v95-rebuild.csv")
    for r,case in zip(rows,(("spec150","v89",497),("query_tiles","v94",5)),strict=True):
        name,source,count = case
        assert (r["target"],r["reference"],int(r["matched"]))==case
        assert r["reference_sha256"]==digest((B/f"{source}-instructions.csv").read_bytes())
        assert len(r["binary_sha256"])==64
        print(name,count,"matched",source)


if __name__=="__main__":
    if __debug__ and sys.argv[1:]==["export"]:
        save(95,"rebuild",list(verify()))
    elif not __debug__ or len(sys.argv)!=1:
        raise SystemExit("enable assertions")
    check()
