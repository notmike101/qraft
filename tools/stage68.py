"""Validate full-size expert staging with production weights and no generation."""
import json
from pathlib import Path
import sys
from statistics import mean

from opening58 import B, read
from shared65 import verify
from session68 import save

BINARY = "aa3c04ed2e494d556fab5b0d6b168d14ea1b1a29e10978041b6be5d69a6e2a69"
PLAN = [(8,13,0), (8,13,1), (4,13,1), (10,13,1), (16,13,1), (20,13,1), (8,10,1), (8,10,0)]
PLAN += PLAN[::-1]


def inputs():
    for i,config in enumerate(PLAN):
        base = Path(f"results/v68-stage-{i}")
        verify(base, BINARY)
        assert list(map(int, json.loads(base.with_suffix(".args").read_bytes()))) == list(config)
        row, = read(base.with_suffix(".csv"))
        assert not any(x in base.with_suffix(".err").read_bytes() for x in (b"CUDA error",b"failed"))
        yield dict(index=i, **row, binary_sha256=BINARY)


def check():
    rows=read(B/"v68-stage.csv")
    for i,(r,config) in enumerate(zip(rows,PLAN,strict=True)):
        assert r["binary_sha256"]==BINARY and int(r["index"])==i
        assert tuple(int(r[k]) for k in ("workers","layers","overlap"))==config
        assert int(r["host_bytes"])==21390950400
        assert int(r["device_bytes"])==21390950400-486539264*config[1]
        assert int(r["free_bytes"])>=640*2**20 and float(r["load_ms"])>0
    for config in dict.fromkeys(PLAN):
        times=[float(r["load_ms"]) for r,c in zip(rows,PLAN,strict=True) if c==config]
        assert len(times)==2
        print(*config,"setup ms",*(round(t,2) for t in times),"mean",round(mean(times),2))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("enable assertions")
    if sys.argv[1:]:
        save("stage",list(inputs()))
    check()
