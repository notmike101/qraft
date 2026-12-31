"""Price v263 controlled joins on v261 demand. Offline diagnostic only."""
import csv
from collections import Counter

import numpy as np
from compare259 import fields, records
from residency249 import capacities, replay, source
from storage226 import save


def predict(case):
    seq,cap,cost,budget,_,p,h,minimum,_=source(case)
    prior=(p+.001*h)/1.001
    if case=="cache":
        budget+=(192000-150000)*2048*8
    alloc=capacities(prior,cost,budget,minimum)
    ref=records(f"hit261-{case}-a")
    assert fields(ref,"expert_cache ")[0]["capacity"]==str(alloc.sum())
    distribution=Counter()
    def count(phase,width,faults):
        for n,frequency in enumerate(np.bincount(faults)):
            if frequency:
                distribution[phase,width,n]+=int(frequency)
    misses,_,_=replay(seq,alloc,prior,.999,False,False,0,.125 if case=="cache" else 1.,2,observe=count)
    expected=[int(r["misses"]) for r in fields(ref,"bank_steps=")]
    turns=misses[::2]+misses[1::2] if case=="cache" else misses
    assert list(turns.sum(1))==expected
    assert sum(n*k for (_,_,n),k in distribution.items())==sum(expected)
    with open("benchmarks/v263-probe.csv") as f:
        prices={(int(r["width"]),int(r["misses"])):float(r["saved_us"]) for r in csv.DictReader(f)}
    rows=[]
    for (phase,width,n),calls in sorted(distribution.items()):
        stage="input" if case=="cache" and phase%2==0 else "verify"
        # Linear interpolation between measured counts. Clamp beyond eight.
        price=0 if width==1 else np.interp(n,[0,1,2,4,8],[prices[width,k] for k in (0,1,2,4,8)])
        rows.append(dict(case=case,turn=phase//2 if case=="cache" else phase,stage=stage,width=width,
                         misses=n,calls=calls,estimated_saved_ms=calls*price/1000))
    assert sum(r["calls"] for r in rows)==40*sum(map(len,seq))
    return rows


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    results=[]
    for case in ("fixed","cache"):
        rows=predict(case)
        results+=rows
        for stage in ("verify","input"):
            for width in (2,3,4,6,8):
                batch=[r for r in rows if r["stage"]==stage and r["width"]==width]
                if batch:
                    print(case,stage,width,sum(r["calls"] for r in batch),sum(r["calls"] for r in batch if r["misses"]),
                          round(sum(r["estimated_saved_ms"] for r in batch),2))
    save("benchmarks/v263-weighted.csv",results)
