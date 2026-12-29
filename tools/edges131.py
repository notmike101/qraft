"""Audit dense, transition, tail and maximum-context cases for the production split."""
from pathlib import Path
import csv
import json
import sys

from tiles94 import save
from opening58 import B, digest, read


def expected():
    for first in range(1,2050,256):
        yield first,256
    for end in (2053,150000,192574,251669,262144):
        for n in (1,2,3,4,6,8,240,256):
            yield end-n+1,n


def export(version=131):
    data = []
    for seed in (version,version+1):
        src = Path(f"results/v{version}-edge-{seed}.csv")
        assert digest(src.read_bytes())==json.loads(src.with_suffix(".hash").read_bytes())["Hash"].lower()
        assert not src.with_suffix(".err").read_bytes()
        data.extend(read(src))
    log = Path(f"results/v{version}-memcheck.log").read_text().splitlines()
    assert log[0].endswith("COMPUTE-SANITIZER") and log[-1].endswith("ERROR SUMMARY: 0 errors")
    data.extend(csv.DictReader(log[1:-1]))
    save(version,"edges",data)


def check(version=131):
    cases = [(seed,f,n) for seed in (version,version+1) for f,n in expected()]
    cases.extend([(version,2051,3),(version,262141,4)])
    for (seed,first,n),r in zip(cases,read(B/f"v{version}-edges.csv"),strict=True):
        assert (seed,first,n)==tuple(int(r[k]) for k in ("seed","first","batch"))
        splits = sum((4*min(512,i//4)+i%4+63)//64 for i in range(first,first+n))
        assert int(r["partial_floats"])==splits*16*258 and int(r["output_floats"])==4*4096*n
    print("98 boundary comparisons plus two memcheck cases. Four combine modes.")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"],["133"],["133","export"],["137"],["137","export"]):
        raise SystemExit("Use [133 or 137] [export] with assertions enabled.")
    version = int(sys.argv[1]) if sys.argv[1:2] in (["133"],["137"]) else 131
    if "export" in sys.argv:
        export(version)
    check(version)
