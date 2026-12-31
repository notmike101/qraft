"""Count reuse and demand when coalescing only adjacent full known-input batches."""
import csv

import numpy as np

from compare259 import records, fields
from residency249 import source, capacities
from storage226 import save


def load():
    seq,_,cost,budget,_,calib,prompt,minimum,_=source("cache")
    prior=(calib+.001*prompt)/1.001
    cap=capacities(prior,cost,budget+42000*2048*8,minimum)
    assert (cost==2301952).all() and cap.sum()==7783
    return seq,cap,prior,prompt


def replay(seq,cap,prior,group=1):
    order=np.argsort(np.argsort(-prior,axis=1,kind="stable"),axis=1)
    resident=order<cap[:,None]
    heat=np.float32(256*prior)
    decay=float(np.float32(.999))
    rows=[]
    for phase,part in enumerate(seq):
        if phase>=2:
            heat*=np.float32(.125)
        known=phase%2==0
        widths=part[:,0].sum(1)//8
        # Only whole groups preceding the final logit-producing block.
        bulk=(int(widths.sum())-1)//8 if known and len(part) else 0
        assert (widths[:bulk]==8).all()
        if known:
            assert bulk in (0,75,93)
        i=0
        while i<len(part):
            step=group if i+group<=bulk else 1
            batch=part[i:i+step]
            width=int(widths[i:i+step].sum())
            for demand in batch:
                heat=np.float32(heat.astype(float)*decay+demand)
            uses=batch.sum(axis=0,dtype=np.int32)
            active=uses>0
            cold=active & ~resident
            faults=cold.sum(1)
            # Preserve every active expert, even for the hypothetical wider groups.
            for l in np.flatnonzero(faults):
                free=resident[l]&~active[l]
                drop=np.argsort(np.where(free,heat[l],np.inf),kind="stable")[:faults[l]]
                assert free[drop].all()
                resident[l,drop]=False
                resident[l]|=active[l]
            assert (resident.sum(1)==cap).all() and resident[active].all()
            rows.append(dict(group=group,turn=phase//2,stage="verify" if not known else "bulk" if i<bulk else "tail",
                             width=width,calls=40,selected=uses.sum(),unique=active.sum(),
                             max_active=active.sum(1).max(),leaders=((uses+3)//4).sum(),
                             misses=faults.sum(),affected=np.count_nonzero(faults),max_fills=faults.max(),
                             singletons=np.count_nonzero(uses==1)))
            i+=step
    return rows


def totals(rows):
    groups={}
    for r in rows:
        key=(r["group"],r["turn"],r["stage"],r["width"])
        if key not in groups:
            groups[key]=r.copy()
            continue
        acc=groups[key]
        for k in ("calls","selected","unique","leaders","misses","affected","singletons"):
            acc[k]+=r[k]
        for k in ("max_active","max_fills"):
            acc[k]=max(acc[k],r[k])
    return list(groups.values())


def run():
    seq,cap,prior,prompt=load()
    ref=records("split263-cache-a")
    expected=[int(r["misses"]) for r in fields(ref,"bank_steps=")]
    with open("benchmarks/v263-weighted.csv") as f:
        demand=list(csv.DictReader(f))
    exported=[]
    for g in (1,2,4,8):
        rows=totals(replay(seq,cap,prior,g))
        if g==1:
            assert [sum(r["misses"] for r in rows if r["turn"]==i) for i in range(4)]==expected
            # The final logit-producing tail itself has width eight on turn 3.
            joined=[dict(r,stage="verify" if r["stage"]=="verify" else "input") for r in rows]
            for r in totals(joined):
                hist=[k for k in demand if k["case"]=="cache" and int(k["turn"])==r["turn"]
                      and k["stage"]==r["stage"] and int(k["width"])==r["width"]]
                assert r["calls"]==sum(int(k["calls"]) for k in hist)
                assert r["misses"]==sum(int(k["calls"])*int(k["misses"]) for k in hist)
        for stage in ("bulk","tail","verify"):
            data=[r for r in rows if r["stage"]==stage]
            print(g,stage,*(sum(r[k] for r in data) for k in ("selected","unique","leaders","misses","affected")),
                  max(r["max_active"] for r in data),max(r["max_fills"] for r in data))
        exported+=rows
    return exported


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    save("benchmarks/v264-groups.csv",run())
