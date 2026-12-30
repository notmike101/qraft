"""Verify fixed-path compatibility on the v201 agent-only build."""
import json
from statistics import mean
import sys

from compare16 import process, signatures
from compare18 import compare
from live201 import B, BINARY, ROOT
from opening58 import read, request_rows
from tiles94 import save


LABELS = ("v201-fixed-a","v201-fixed-b")
SOURCE = "v147-keep192"


def export():
    prior,reference = process(SOURCE)
    names = [SOURCE,*LABELS]
    compare(names,draft_rows={name:26624 for name in names})
    for name in LABELS:
        root,meta = process(name)
        assert meta["sha256"]==BINARY and meta["args"][1:]==reference["args"][1:]
        assert "--phase-aging" not in meta["args"] and "--row-aging" not in meta["args"]
        for key in ("bank_steps=","kv_misses=","widths_123468 "):
            assert signatures(root,key)==signatures(prior,key)
        loaded = json.loads((ROOT/f"v201-loaded-{name}.json").read_text(encoding="utf-8-sig"))
        records = json.loads((ROOT/"v201-files.json").read_text(encoding="utf-8-sig"))
        assert len(loaded)==5 and sorted(loaded)==sorted(r["Path"] for r in records[-5:])
        yield from request_rows(name,root,meta,False,True)


def check():
    ref = [r for r in read(B/"v192-trials.csv") if r["label"]==SOURCE]
    assert len(ref)==6
    rows = read(B/"v201-fixed.csv")
    assert len(rows)==12
    rates = []
    intervals = 0
    ms = 0.
    for i,r in enumerate(rows):
        assert r["binary_sha256"]==BINARY and r["label"]==LABELS[i//6]
        assert int(r["seed"])==16+i%6 and int(r["free"])>=640*2**20
        assert int(r["eos"])==1 and int(r["cached"])==(150000 if i%6 else 0)
        assert int(r["evaluated"])==(0 if i%6 else 150000)
        for k in ("output_ids_sha256","visible","eos","rounds","proposals","accepted","rollbacks",
                  "expert_bytes","kv_bytes"):
            assert r[k]==ref[i%6][k]
        n = int(r["visible"])-1
        elapsed = float(r["last_ms"])-float(r["ttft_ms"])
        rates.append(1000*n/elapsed)
        intervals += n
        ms += elapsed
    assert intervals==4250
    speed = 1000*intervals/ms
    prefill = [float(r["prefill_ms"])/1000 for r in rows[::6]]
    print("Fixed fresh",prefill,"mean",mean(prefill),"pooled",speed,"min",min(rates),
          "passing",sum(t>=300 for t in rates),"of",len(rates))
    print("min free MiB",min(int(r["free"]) for r in rows)/2**20)
    for label,r,rate in zip((r["label"] for r in rows),rows,rates):
        print(label,r["seed"],rate)
    return speed,min(rates)


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Run with assertions enabled and optional export.")
    if sys.argv[1:]:
        save(201,"fixed",list(export()))
    check()
