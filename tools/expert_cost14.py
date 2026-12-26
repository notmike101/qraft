"""Account for actual grouped products in an audited verification workload.

The counts are logical packed weight bytes per expert dot product. This is a
reuse model, not a DRAM counter. Caches, coalescing, activation traffic, and
the shared experts are outside these numbers.
"""
import csv
import re
import sys
import numpy as np
from expert13 import load, P

if not __debug__:
    raise RuntimeError("Enable assertions")

seq, _, size, _ = load(P/"v13-routes.bin")
cases = np.concatenate(seq, axis=0)
widths = cases.sum(axis=(1,2)) // 320
assert np.all(np.isin(widths, [1,2,4,8]))
assert cases.sum() == 807040 and len(cases) == 536
control = (P/"v4-v13-audit"/"log.txt").read_text()
for tag in sys.argv[1:]:
    with (P/tag/"timings.csv").open() as f:
        streams = list(csv.DictReader(f))
    assert len(streams)==len(seq)
    assert [len(a) for a in seq] == [int(r["rounds"]) for r in streams]
    assert [int(a.sum()//320) for a in seq] == [int(r["bank_steps"]) for r in streams]
    log = (P/tag/"log.txt").read_text()
    hist = [list(map(int,x.split())) for x in re.findall(r"^widths ([\d ]+)$",log,re.M)]
    assert hist == [[int((a.sum(axis=(1,2))==w*320).sum()) for w in (1,2,4,8)] for a in seq]
    ids = re.findall(r"^generated_ids .+$",log,re.M)
    assert len(ids)==6 and ids == re.findall(r"^generated_ids .+$",control,re.M)
    print(tag, "matching audited width counts and round counts")

def payload(a):
    return int(a.sum(axis=(0,2)) @ size)

rate = float(re.search(r"stream .*?us ([\d.]+)", (P/"probe.txt").read_text())[1])
print("stream GB/s",rate)
for width in (1,2,4,8,None):
    a = cases if width is None else cases[widths==width]
    grouped = (a+3)//4
    extra = (a%4==3)
    count = np.bincount(a.ravel(), minlength=9)[1:]
    base = payload(a)
    current = payload(grouped)
    single = payload(a>0)
    print("width", width or "all", len(a), "rounds, counts for multiplicities 1..8", *count)
    print("logical weight MB per round",
          *[round(n/len(a)/1e6,3) for n in (base,current,single)],
          "unbatched, groups of four, ideal distinct")
    print("padded route %", round(100*int(extra.sum())/int(a.sum()),3),
          "extra weight % over ideal",round(100*(current/single-1),3),
          "equivalent streaming ms/round",round((current-single)/len(a)/rate/1e6,5))