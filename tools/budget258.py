"""Estimate expert demand vs paging more of the immutable opening, before testing KV cost."""
import csv
from pathlib import Path
import re
import sys

import numpy as np

from residency249 import source, replay, capacities
from storage226 import save


def experiment():
    seq,cap,cost,budget,_,p,h,minimum,_=source("cache")
    prior=(p+.001*h)/1.001
    with open("benchmarks/v249-appends.csv") as f:
        expected=[int(r["misses"]) for r in csv.DictReader(f) if float(r["scale"])==.125]
    rows=[]
    for tokens in (150000,160000,176000,192000):
        added=(tokens-150000)*2048*8
        alloc=capacities(prior,cost,budget+added,minimum)
        assert (cost==2301952).all() and 0<=budget+added-int(alloc@cost)<cost[0]
        misses,_,rounds=replay(seq,alloc,prior,.999,False,False,0,.125,2)
        if not added:
            assert np.array_equal(cap,alloc) and list(misses.sum(1))==expected
        for stage,row in enumerate(misses):
            rows.append(dict(paged_tokens=tokens,slots=int(alloc.sum()),extra_backing=added,
                             turn=stage//2,stage="verify" if stage%2 else "input",
                             expert_misses=row.sum(),expert_bytes=row@cost,steps_with_misses=rounds[stage],
                             expert_bytes_saved=(expected[stage]-row.sum())*cost[0]))
        print(tokens,alloc.sum(),misses.sum(),misses[1::2].sum(),(sum(expected)-misses.sum())*cost[0])
    save("benchmarks/v258-forecast.csv",rows)


def profile():
    rows=[]
    for case,index in (("fixed",0),("cache",3)):
        base=Path("profiles")/("v258-"+case)
        err=base.with_suffix(".err").read_text().splitlines()
        ref=Path(f"results/fade250-{case}-a/log.txt").read_text().splitlines()
        def metrics(lines):
            def get(key,k=0):
                return dict(re.findall(r"(\w+)=([\d.]+)",[s for s in lines if s.startswith(key)][k]))
            return [int(get("expert_cache ")["capacity"]),int(get("bank_steps=",index)["misses"]),
                    int(get("kv_misses=",index)["kv_misses"]),int(get("run=",index)["free"])]
        actual=metrics(err)
        control=metrics(ref)
        assert actual[2]==control[2]
        with open(f"benchmarks/v258-{case}-span.csv") as f:
            span,=list(csv.DictReader(f))
        with open(f"benchmarks/v258-{case}.csv") as f:
            ledger=list(csv.DictReader(f))
        assert sum(int(r["alone_ns"]) for r in ledger)==int(span["alone_ns"])
        names=["copyPlanes","coldGate","tiledGate","panelDown","dense_six::verify","dense_six::project","kvfifo::fill"]
        names.append("other")
        for name in names:
            kernels=[r for r in ledger if next((n for n in names[:-1] if n+"<" in r["kernel"] or n+"(" in r["kernel"]),"other")==name]
            rows.append(dict(case=case,reply=index,group=name,
                      calls=sum(int(r["calls"]) for r in kernels),sum_ns=sum(int(r["sum_ns"]) for r in kernels),
                      alone_ns=sum(int(r["alone_ns"]) for r in kernels),
                      slots=actual[0],normal_slots=control[0],turn_misses=actual[1],normal_turn_misses=control[1],
                      turn_kv_misses=actual[2],free_bytes=actual[3],binary=base.with_suffix(".log").read_text(errors="replace").splitlines()[0]))
            print(case,name,round(rows[-1]["alone_ns"]/1e6,2))
        assert sum(r["calls"] for r in rows if r["case"]==case)==int(span["activities"])
    save("benchmarks/v258-groups.csv",rows)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    {"forecast":experiment,"profile":profile}[sys.argv[1]]()
