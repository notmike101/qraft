"""Check the entire v147 dispatch plus the eight integrated prefill kernels."""
from pathlib import Path
import sys

from concurrent.futures import ThreadPoolExecutor
from basalt70 import functions, instructions
from opening58 import B, digest, read
from tiles94 import save as write

NATIVE = Path("build/split192/spec150.exe")
BINARY = "335c0cf3e7dc6992bd670093497fc38f4e87eebfed4423bcd133367b12f582a2"


# One fallback changed scheduling even after isolation. Pin both versions,
# and require proof from both complete traces that it never executed.
FALLBACK = ("_Z12matrixExpertILi14ELi8ELb0ELi4ELb1ELi1ELb1ELb0ELi3ELi0ELi0ELb0E"
            "11RouteGroupsILi512EEEvPKT11_PKhPKfPfiiib")
FALLBACK_SHA = "5b62bdbcc1aa8af4d63792990d9bfdc3820b32a0359bc68ce459b9380d67273b"


def save(name,rows):
    write(192,name,rows)


def check():
    data=read(B/"v192-instructions.csv")
    current={r["symbol"]:r for r in data}
    assert len(data)==len(current)
    previous={r["symbol"]:r for r in read(B/"v179-instructions.csv")}
    assert len(previous)==569
    drift=read(B/"v192-compile.csv")
    assert len(drift)==len({r["symbol"] for r in drift})==43
    for r in drift:
        old=previous[r["symbol"]]
        assert r["reference_sha256"]==r["rebuilt_sha256"]==old["sha256"]!=r["combined_sha256"]
        assert r["reference_count"]==r["rebuilt_count"]==old["count"]
    for name,row in previous.items():
        actual=current.pop(name)
        if name==FALLBACK:
            assert actual["count"]==row["count"]=="1632"
            assert actual["sha256"]==FALLBACK_SHA!=row["sha256"]
        else:
            assert actual==row,name
    assert len(current)==8,current.keys()
    for version,required in ((189,("parityDown","parityUpILb0")),
                             (190,("activatePack",)),
                             (191,("first_rows4pack","first_rows5match","first_rows5index",
                                   "first_rows7projectILb1","first_rows7scatterILb1"))):
        prior=read(B/f"v{version}-instructions.csv")
        for part in required:
            row,=[r for r in prior if part in r["symbol"]]
            assert current.pop(row["symbol"])==row,part
    assert not current
    print(len(data)-9,"unchanged kernels, one pinned Q6 fallback and eight matched additions.")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export needs the v192 executable.")
    if sys.argv[1:]:
        assert digest(NATIVE.read_bytes())==BINARY
        symbols=sorted(functions(NATIVE))
        assert len(symbols)==len(set(symbols))
        # Disassemble independent batches concurrently. Keep stable symbol order.
        batches=[symbols[i:i+48] for i in range(0,len(symbols),48)]
        with ThreadPoolExecutor(max_workers=6) as workers:
            groups=workers.map(lambda batch:instructions(NATIVE,batch),batches)
            save("instructions",[dict(symbol=k,count=n,sha256=h)
                                 for group in groups for k,(n,h) in sorted(group.items())])
    check()
