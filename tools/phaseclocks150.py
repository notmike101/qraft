"""Estimate clocks during the middle of prompt work and sustained decode.

Anchor the final active interval to the last high-utilization sample before
teardown. Leave guard intervals at each end to avoid phase contamination.
Samples are for context only. CLI visible timestamps are authoritative.
"""
import csv
from datetime import datetime
from pathlib import Path
import statistics as st
import sys


def summarize(label):
    path = Path("results") / label
    with (path / "timings.csv").open() as f:
        answers = list(csv.DictReader(f))
    with (path / "gpu.csv").open() as f:
        rows = list(csv.reader(f, skipinitialspace=True))
    assert len(answers) == 6 and all(row["eos"] == "1" for row in answers)
    decode = sum(float(x["wall_ms"]) for x in answers)/1000-float(answers[0]["ttft_ms"])/1000
    prefill = float(answers[0]["prefill_ms"])/1000
    active = [(datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f"), row) for row in rows[1:]
              if len(row)==9 and float(row[2])>=90 and float(row[1])>23000]
    reference = active[-1][0]
    bounds = [("generation",1,decode-1)]
    if prefill>20:
        bounds.append(("prefill",decode+5,decode+prefill-5))
    for phase,lo,hi in bounds:
        keep = [row for time,row in active if lo < (reference-time).total_seconds() < hi]
        assert len(keep)>=10
        core = [int(row[5]) for row in keep]
        print(label,phase,"n",len(keep),"MHz min/median/max",min(core),st.median(core),max(core),
              "median W",round(st.median(float(row[4]) for row in keep),2),
              "max C",max(float(row[3]) for row in keep),"link",sorted(set((row[7],row[8]) for row in keep)))


for name in sys.argv[1:]:
    summarize(name)
