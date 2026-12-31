"""Causal Q5 residency replay. Do not use future route traces for model input."""
from pathlib import Path
from hashlib import sha256
import json
import re
import sys

import numpy as np

from demand21 import read_routes
from expert13 import load, capacities
from storage226 import save
from runs233 import ROOT, counters
from qualification234 import opening
from heldout244 import TILE


def source(case):
    label=f"audit249-{case}-a"
    path=ROOT/label
    base=ROOT/f"tile247-{case}-a"
    routes=ROOT/(label+"-routes.bin")
    prefill=ROOT/(label+"-prefix.bin")
    draws=ROOT/(label+"-draws.csv")
    info=json.loads((path/"identity.json").read_text())
    assert info["sha256"]==TILE and info["code"]==0
    args=info["args"][1:]
    for opt,file in (("--audit-draws",draws),("--audit-experts",routes),
                     ("--audit-prefill",prefill)):
        if opt=="--audit-prefill" and case!="fixed":
            continue
        i=args.index(opt)
        assert Path(args[i+1])==file
        del args[i:i+2]
    exp=json.loads((base/"identity.json").read_text())["args"][1:]
    assert [v for v in args if not v.endswith("-inputs")]==[v for v in exp if not v.endswith("-inputs")]
    log=(path/"log.txt").read_text()
    assert "prompt_gdn_q6=1" in log and "panel_gdn_q6=1" in log
    def signature(p):
        keys=("generated_ids ","cached=","agent_done=","bank_steps=","kv_misses=","prompt_ids ","widths_123468 ")
        return [s for s in (p/"log.txt").read_text().splitlines() if s.startswith(keys)]
    assert signature(path)==signature(base)
    assert (path/"out.txt").read_bytes()==(base/"out.txt").read_bytes()
    minimum=int(re.search(r"ranked_banks min=(\d+)",log)[1])
    if case=="cache":
        assert minimum==160 and opening(label)==opening(base.name)
        session=json.loads((path/"agent.json").read_text())
        assert len(session["turns"])==4 and all(t["passed"] for t in session["turns"])
        seq,cap,cost,budget,observed,prior,hist=read_routes(routes,log,session,protected=0)
    else:
        assert minimum==192
        seq,cap,cost,observed=load(routes)
        assert (observed.sum(1)==list(map(int,re.findall(r"bank_steps=\d+ misses=(\d+)",log)))).all()
        budget=int(cap@cost)+int(re.search(r"ranked_banks .*remaining=(\d+)",log)[1])
        raw=np.fromfile(ROOT/"v4-answers/routing.bin",np.int32)
        assert tuple(raw[:2])==(0x52545134,1)
        prior=raw[3:].reshape(40,256)/(8.*raw[2])
        prefix=np.fromfile(prefill,np.uint8).reshape(40,150000,8)
        assert (np.diff(np.sort(prefix,axis=2),axis=2)>0).all()
        hist=np.array([np.bincount(row.ravel(),minlength=256) for row in prefix])/(8.*150000)
    assert np.allclose(hist.sum(1),1) and np.allclose(prior.sum(1),1)
    assert np.array_equal(capacities((prior+.001*hist)/1.001,cost,budget,minimum),cap)
    print(case,"misses",observed.sum(),"capacity",cap.sum(),"MiB",round(cap@cost/2**20))
    check=dict(case=case,binary=TILE,route_sha256=sha256(routes.read_bytes()).hexdigest(),
               draws_sha256=sha256(draws.read_bytes()).hexdigest(),output_sha256=sha256((path/"out.txt").read_bytes()).hexdigest(),
               min_free_MiB=counters(label)["min_sample_free_MiB"],slots=cap.sum(),budget=budget)
    return seq,cap,cost,budget,observed,prior,hist,minimum,check


def replay(seq,cap,prior,decay,once,row_clock,boost,boundary=1.,start=2,*,observe=None):
    rank=np.argsort(np.argsort(-prior,axis=1,kind="stable"),axis=1)
    resident=rank<cap[:,None]
    heat=np.float32(256*prior)
    recent=np.zeros_like(heat)
    misses=np.zeros((len(seq),40),np.int64)
    affected=np.zeros_like(misses)
    rounds=np.zeros(len(seq),np.int64)
    retention={n:float(np.float32(decay**(n if row_clock else 1))) for n in range(1,9)}
    for phase,part in enumerate(seq):
        # For an appended input, age the old response at entry and the
        # new input at exit. The optional start=1 diagnostic also ages the initial prior.
        if boundary!=1. and phase>=start:
            heat*=np.float32(boundary)
        for demand in part:
            width=int(demand[0].sum())//8
            active=demand>0
            # Match CUDA fused multiply-add by rounding after the sum.
            heat=np.float32(heat.astype(float)*retention[width]+(active if once else demand))
            if boost:
                recent=np.float32(recent.astype(float)*float(np.float32(.90))+active)
            faults=(active & ~resident).sum(axis=1)
            if observe is not None:
                observe(phase,width,faults)
            misses[phase]+=faults
            affected[phase]+=faults>0
            rounds[phase]+=bool(faults.any())
            for l in np.flatnonzero(faults):
                h=heat[l] if not boost else heat[l]+np.float32(boost)*recent[l]
                free=resident[l]&~active[l]
                drop=np.argsort(np.where(free,h,np.inf),kind="stable")[:faults[l]]
                assert free[drop].all()
                resident[l,drop]=False
                resident[l]|=active[l]
                assert resident[l].sum()==cap[l] and resident[l,active[l]].all()
    return misses,affected,rounds


def plans():
    yield "control",.001,.999,False,False,0
    yield "row",.001,.999,True,True,0
    for mix in (0.,.03,.25,1.):
        yield "prior"+str(mix),mix,.999,False,False,0
    for decay in (.999,.995,.985,.95,.90):
        for once in (False,True):
            if decay==.999 and not once:
                continue
            yield f"heat{decay}-{int(once)}",.001,decay,once,False,0
    for boost in (1,4,16,64):
        yield "recent"+str(boost),.001,.999,False,False,boost


def study(case):
    seq,cap,cost,budget,observed,p,h,minimum,check=source(case)
    details=[]
    totals=[]
    for name,mix,decay,once,clock,boost in plans():
        prior=(p+mix*h)/(1+mix)
        alloc=capacities(prior,cost,budget,minimum)
        assert alloc@cost==cap@cost
        misses,affected,rounds=replay(seq,alloc,prior,decay,once,clock,boost)
        if name=="control":
            predicted=misses if case=="fixed" else misses[::2]+misses[1::2]
            assert np.array_equal(predicted,observed),np.argwhere(predicted!=observed)[:5]
        for phase,row in enumerate(misses):
            turn=phase if case=="fixed" else phase//2
            stage="verify" if case=="fixed" or phase%2 else "input"
            totals.append(dict(case=case,policy=name,turn=turn,stage=stage,steps=len(seq[phase]),
                               affected_steps=rounds[phase],affected_layers=affected[phase].sum(),
                               misses=row.sum(),bytes=row@cost))
            if name=="control":
                for l in range(40):
                    details.append(dict(case=case,turn=turn,stage=stage,layer=l,slots=alloc[l],
                                        expert_bytes=cost[l],misses=row[l],affected=affected[phase,l]))
        print(case,name,misses.sum(),(misses[1::2].sum() if case=="cache" else misses[0].sum()),flush=True)
    return totals,details,check


def transitions(start):
    seq,cap,cost,budget,observed,p,h,minimum,check=source("cache")
    rows=[]
    for scale in (1.,.5,.25,.125,.0625,.03125,.015625,0.):
        misses,affected,rounds=replay(seq,cap,(p+.001*h)/1.001,.999,False,False,0,scale,start)
        if scale==1.:
            assert np.array_equal(misses[::2]+misses[1::2],observed)
        print(scale,misses.sum(),misses[1::2].sum(),rounds.sum(),flush=True)
        for phase,row in enumerate(misses):
            rows.append(dict(scale=scale,turn=phase//2,stage="input" if phase%2==0 else "verify",
                             affected_steps=rounds[phase],affected_layers=affected[phase].sum(),
                             misses=row.sum(),bytes=row@cost))
    name="appends" if start==2 else "boundaries"
    save(f"benchmarks/v249-{name}.csv",rows)


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["fixed"],["cache"],["append"]):
        raise SystemExit("residency249.py fixed|cache|append")
    case=sys.argv[1]
    if case=="append":
        transitions(1)
        transitions(2)
        sys.exit(0)
    totals,details,check=study(case)
    save(f"benchmarks/v249-{case}.csv",totals)
    save(f"benchmarks/v249-{case}-layers.csv",details)
    save(f"benchmarks/v249-{case}-check.csv",[check])
