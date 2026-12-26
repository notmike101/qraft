"""Logical weight-set volume on observed routes. No counter or performance extrapolation."""
from pathlib import Path
import re
import numpy as np
from compare16 import process,signatures
from compare19 import check
from expert13 import load,prefill,simulate,capacities
from demand21 import read as agent_read


def fixed():
    label="v23-audit-inter"
    path=Path("results")/(label+"-routes.bin")
    check(["v23-inter",label],False,"--audit-experts","audit",(str(path),))
    seq,allocated,cost,faults=load(path)
    prior,hist=prefill()
    p=(prior+.001*hist)/1.001
    assert np.array_equal(simulate(seq,allocated,p,96),faults)
    assert faults.shape==(6,40)
    print("Saved-prefix route replay matches all 240 stream/layer counts",faults.sum())
    for suffix in "ab":
        folder,_=process("v4-v23-live-inter-"+suffix)
        assert signatures(folder,"generated_ids ")==signatures(path.parent/label,"generated_ids ")
        assert signatures(folder,"widths_123468 ")==signatures(path.parent/label,"widths_123468 ")
        text=(folder/"log.txt").read_text()
        budget=int(re.search(r"bank_init slots=\d+ bytes=(\d+)",text)[1])
        budget+=int(re.search(r"ranked_banks min=\d+ max=\d+ remaining=(\d+)",text)[1])
        cap=capacities(p,cost,budget)
        assert cap.sum()==8824
        expected=simulate(seq,cap,p,96)
        rows=[dict(x.split("=") for x in l.split()) for l in signatures(folder,"bank_steps=")]
        assert expected.sum(1).tolist()==[int(r["misses"]) for r in rows]
        assert (expected@cost).tolist()==[int(r["link_bytes"]) for r in rows]
        print("Validated fresh fill counts and bytes per stream",suffix)
    return seq,cap,cost,p


def analyze(name,seq,cap,cost,p,agent=False):
    print(name,"protected, misses, total GB, verification GB")
    for k in [0,16,32,64,96]:
        misses=simulate(seq,cap,p,k)
        gb=misses@cost/1e9
        print(k,misses.sum(),round(gb.sum(),6),round(gb[1::2].sum() if agent else gb.sum(),6))
    rows=np.concatenate(seq[1::2] if agent else seq)
    widths=rows[:,0,:].sum(1)//8
    assert np.all(rows.sum(2)==8*widths[:,None])
    assert np.all(rows.max((1,2))<=widths)
    print("width, rounds, raw GB/round, grouped GB/round, unique GB/round, % removable by perfect in-round reuse")
    for b in [1,2,3,4,6,8,0]:
        take=(widths==b) if b else (widths>0)
        sample=rows[take]
        group=np.where(widths[take]>=4,4,2)[:,None,None]
        # Slots repeat up to four times per leader. Triples repeat the third
        # activation internally but load a single weight set.
        def mean_gb(counts): return float(counts.sum((0,2))@cost)/len(sample)/1e9
        raw=mean_gb(sample)
        merged=mean_gb((sample+group-1)//group)
        unique=mean_gb(sample>0)
        assert raw>=merged>=unique
        print(b or "all",len(sample),round(raw,4),round(merged,4),round(unique,4),round(100*(1-unique/merged),3))


if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    analyze("150K",*fixed())
    seq,cap,cost,_,observed,p,hist=agent_read("agent21-demand")
    p=(p+.001*hist)/1.001
    actual=simulate(seq,cap,p,96)
    assert np.array_equal(actual[::2]+actual[1::2],observed)
    check(["agent21-pair","agent21-demand"],True,"--audit-experts","demand",
          (str(Path("results")/"agent21-demand-routes.bin"),))
    analyze("192K",seq,cap,cost,p,True)
