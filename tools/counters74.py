"""Re-profile the complete six- and four-chunk paths linked into the engine."""
from pathlib import Path
import sys

from isa74 import HASH
from opening58 import B, read
from strip73 import counters
from sweep74 import save


def check():
    old = read(B/"v73-compute.csv")
    current = read(B/"v74-compute.csv")
    assert len(current)==len(old)==100
    for row,ref in zip(current,old,strict=True):
        assert all(row[k]==ref[k] for k in ("gate","parts","window","index","kernel","grid","block","registers"))
        assert int(row["elapsed_ns"])>0
    for bits in (4,5):
        for parts in (4,6):
            rows = [r for r in current if int(r["gate"])==bits and int(r["parts"])==parts]
            assert len(rows)==(12//parts)*10
            def total(k):
                return sum(int(r[k]) for r in rows)
            print("gate",bits,"chunks",parts,"summed ms, DRAM read/write MB, instructions M",
                  *(round(total(k)/1e6,4) for k in ("elapsed_ns","dram_read","dram_write","inst")))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        for bits in (4,5):
            log = Path(f"results/v74-mem-{bits}.log").read_text(encoding="utf-8-sig")
            assert "ERROR SUMMARY: 0 errors" in log and log.count(",50331648,-1,")==2
        save("compute",list(counters(74,HASH)))
    else:
        assert len(sys.argv)==1
    check()
