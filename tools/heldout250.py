"""Untimed held-out route audits. Reconstruct both policies from one observed route sequence."""
import json
import sys
from hashlib import sha256
import numpy as np

from demand21 import read_routes
from parity235 import verify
from residency249 import replay
from runs233 import ROOT, counters, save

EXE="0af68d0b5247e2ecad4e607dc53b5a6d1188e036c725332cb0427aabdd4c0b78"


def check(case):
    assert case in ("batch","mail")
    name=f"q250-{case}-a"
    ctl=f"q247-{case}-a"
    trace=ROOT/(name+"-routes.bin")
    folder=ROOT/name
    log=(folder/"log.txt").read_text()
    assert {"age_on_append=1","prompt_gdn_q6=1","panel_gdn_q6=1","cold_gate=2"}<=set(log.splitlines())
    session=json.loads((folder/"agent.json").read_text())
    assert session["input_tokens"]==dict(batch=194007,mail=195398)[case]
    seq,cap,cost,_,observed,p,h=read_routes(trace,log,session,protected=0)
    assert np.all(cost==2301952)
    prior=(p+.001*h)/1.001
    def simulate(scale):
        raw,_,_=replay(seq,cap,prior,.999,False,False,0,scale)
        return raw[::2]+raw[1::2]
    current=simulate(.125)
    assert np.array_equal(current,observed)
    baseline=simulate(1.)
    old=json.loads((ROOT/ctl/"agent.json").read_text())
    assert old["expert_capacity"]==cap.sum()
    assert [t["misses"] for t in old["turns"]]==list(baseline.sum(1))
    expected=[f"misses={row.sum()} link_bytes={row@cost}" for row in current]
    data=verify(name,ctl,expected_fills=expected,audit_routes=True)
    assert data["sha256"]==EXE and data["answers"]==4
    rows=[]
    for i,(a,b) in enumerate(zip(old["turns"],session["turns"],strict=True)):
        assert (a["task"],a["passed"])==(b["task"],b["passed"])
        answer=f"answer-{i}.txt"
        assert (folder/answer).read_bytes()==(ROOT/ctl/answer).read_bytes()
        rows.append(dict(case=case,turn=i,task=b["task"],passed=b["passed"],visible=b["visible"],
                         prior_misses=a["misses"],aged_misses=b["misses"],
                         prior_bytes=a["expert_bytes"],aged_bytes=b["expert_bytes"]))
    data["route_sha256"]=sha256(trace.read_bytes()).hexdigest()
    sample=counters(name)
    print(name,data["visible"],"exact",baseline.sum(),"->",current.sum(),sample["min_sample_free_MiB"],"MiB free")
    return data,rows,sample


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    if len(sys.argv)>1:
        check(sys.argv[1])
    else:
        data,rows,samples=zip(*(check(k) for k in ("batch","mail")))
        save("benchmarks/v250-heldout-parity.csv",data)
        save("benchmarks/v250-heldout.csv",[r for pair in rows for r in pair])
        save("benchmarks/v250-heldout-resources.csv",samples)
