"""Verify the SM 86 hot path and the dense/sparse boundary checks."""
from pathlib import Path
import sys

from basalt70 import instructions
from isa103 import compare
from opening58 import B, digest, read
from tiles94 import save as write

NATIVE = Path("build/bound137/spec150.exe")
BINARY = "77a84d974ecba45c36586d617699eec19a524f7c0d3062362748984f04ff2086"
PROBE = Path("build/bound137/edge_bounded.exe")
PROBE_HASH = "07d303feace85559b64fc5691aa860a7a1b20f0f29d82566d83d777910256cc2"


def save(name,rows):
    write(137,name,rows)


SHARED = ("attendTileILi4ELb0ELi16ELi1E","combineILb0ELb0E","boundedValues")


def probe_rows():
    assert digest(PROBE.read_bytes())==PROBE_HASH
    names = [r["symbol"] for r in read(B/"v137-instructions.csv")
             if any(part in r["symbol"] for part in SHARED)]
    assert len(names)==3
    for name,(count,sha) in sorted(instructions(PROBE,names).items()):
        yield dict(symbol=name,count=count,sha256=sha)


def check():
    old = {r["symbol"]:r for r in read(B/"v131-instructions.csv")}
    new = {r["symbol"]:r for r in read(B/"v137-instructions.csv")}
    probe = {r["symbol"]:r for r in read(B/"v137-probe.csv")}
    assert len(old)==518 and len(new)==522
    for key,row in old.items():
        assert row==new[key],key
    # Verify the ancillary v134 arm separately. Its code differs from
    # v133 after inlining, but neither side of this timing pair uses it.
    extra = set(new)-set(old)
    for tag in ("quadValuesILi0E","boundedValues","short_list7compactILi1E","parallelSelectILi256EN10short_list"):
        key, = (k for k in extra if tag in k)
        ref = "v136-replay-isa.csv" if "short_list" in tag else "v134-instructions.csv"
        r, = (r for r in read(B/ref) if tag in r["symbol"])
        assert (new[key]["count"],new[key]["sha256"])==(r["count"],r["sha256"]),tag
        extra.remove(key)
    assert not extra
    assert len(probe)==3
    for prefix in SHARED:
        key, = (k for k in probe if prefix in k)
        assert probe[key]==new[key],key
    print("All 518 v131 kernels unchanged and three production kernels matched the probe.")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Optional: export with original build.")
    if sys.argv[1:]:
        save("instructions",list(compare(NATIVE,BINARY)))
        save("probe",list(probe_rows()))
    check()
