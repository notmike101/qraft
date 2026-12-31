"""Recheck unrestricted quality against archived held-out paths. No timing inference."""
import json
import sys

import numpy as np

from compare259 import records
from demand21 import read_routes
from parity235 import verify
from residency249 import capacities, replay
from runs233 import ROOT, counters, save


def check(case):
    assert case in ("mail","batch")
    name=f"long259-{case}-a"
    reference=f"q247-{case}-a"
    source=f"q250-{case}-a"
    old=json.loads((ROOT/source/"agent.json").read_text())
    seq,cap,cost,budget,observed,p,h=read_routes(ROOT/(source+"-routes.bin"),
        (ROOT/source/"log.txt").read_text(),old,protected=0)
    prior=(p+.001*h)/1.001
    def demand(alloc):
        raw,_,_=replay(seq,alloc,prior,.999,False,False,0,.125,2)
        return raw[::2]+raw[1::2]
    assert np.all(cost==2301952) and np.array_equal(demand(cap),observed)
    next_cap=capacities(prior,cost,budget+42000*2048*8,160)
    expected=[f"misses={row.sum()} link_bytes={row@cost}" for row in demand(next_cap)]
    lines=records(name)
    assert all(k in lines for k in ("age_on_append=1","prompt_gdn_q6=1","panel_gdn_q6=1",
                                     "paged_prompt_tokens=192000","cold_gate=2"))
    assert [r for r in lines if r.startswith("widths_123468 ")]==[
        r for r in records(reference) if r.startswith("widths_123468 ")]
    new=json.loads((ROOT/name/"agent.json").read_text())
    assert next_cap.sum()==new["expert_capacity"]
    assert old["input_tokens"]==new["input_tokens"]==dict(mail=195398,batch=194007)[case]
    data=verify(name,reference,expected_fills=expected,changed_pages=True)
    assert data["answers"]==4
    rows=[]
    for t,(a,b) in enumerate(zip(old["turns"],new["turns"],strict=True)):
        assert (a["task"],a["passed"])==(b["task"],b["passed"])
        assert (ROOT/name/f"answer-{t}.txt").read_bytes()==(ROOT/source/f"answer-{t}.txt").read_bytes()
        rows.append(dict(case=case,turn=t,task=b["task"],passed=b["passed"],visible=b["visible"],
                         previous_misses=a["misses"],misses=b["misses"],
                         previous_kv=a["kv_bytes"],kv=b["kv_bytes"]))
    sample=counters(name)
    print(name,data["visible"],"matched",sum(r["passed"] for r in rows),"/4",sample["min_sample_free_MiB"])
    return data,rows,sample


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    if sys.argv[1:]:
        check(sys.argv[1])
    else:
        data,rows,samples=zip(*(check(k) for k in ("mail","batch")))
        save("benchmarks/v259-independent-parity.csv",data)
        save("benchmarks/v259-independent.csv",[row for group in rows for row in group])
        save("benchmarks/v259-independent-resources.csv",samples)
