"""Compare causal perturbation voting against the matched Q5 draft, offline only."""
from hashlib import sha256
from pathlib import Path
import subprocess

import numpy as np

import width255 as w
from storage226 import save


TOOL=Path("build/q5m256/proposal_replay.exe")
SHA="2b852d68aebecdb452996f80518496a8cf57ead5fbc4b95348e23407aee86978"


def forecasts(case,a):
    label=f"audit255-{case}-a"
    path=w.ROOT/label/"votes257.csv"
    if not path.exists():
        with path.open("xb") as f:
            subprocess.run([TOOL,w.ROOT/(label+"-choices.bin"),"votes"],stdout=f,check=True)
    raw=np.loadtxt(path,delimiter=",").reshape(7,len(a),17)
    assert np.all(np.isfinite(raw)) and np.all(raw[:,:,:2]==a[:,:2])
    assert np.all(raw[:,:,2]==np.arange(7)[:,None])
    assert np.allclose(raw[0,:,4::2],a[:,5:12],rtol=1.e-14,atol=1.e-14)
    return raw


def evaluate(case):
    a,u,skip,_=w.audit(case)
    original=w.simulate(case,a,u,skip,"control")
    raw=forecasts(case,a)
    # The C++ ranker has already finished before we read any future labels.
    log=(w.ROOT/f"audit255-{case}-a"/"log.txt").read_text().splitlines()
    ids=np.array([int(x) for s in log if s.startswith("generated_ids ") for x in s.split()[1:]])
    assert len(ids)==len(a)
    nxt=np.full((len(a),7),-1)
    for d in range(1,8):
        nxt[:-d,d-1]=np.where(a[:-d,0]==a[d:,0],ids[d:],-1)
    assert (raw[:,:,3::2]>=0).all()
    match=np.cumprod(raw[:,:,3::2]==nxt,axis=2).sum(axis=2)
    assert np.array_equal(match[0],a[:,3])
    rows=[]
    for m,name in enumerate(("greedy","direct","vote0.25","vote0.5","vote1","vote1.5","vote2")):
        alt=a.copy()
        alt[:,3]=match[m]
        alt[:,5:12]=raw[m,:,4::2]
        for weak in (False,True):
            trial=w.simulate(case,a,u,skip,"rate:1",alternative=alt,weak_only=weak)
            for t,(row,ref) in enumerate(zip(trial,original)):
                if m==0:
                    assert all(v==ref[k] for k,v in row.items() if k!="mode")
                delta=np.zeros(9)
                for k in [0]+w.WIDTHS:
                    delta[k]=ref[f"n{k}"]-row[f"n{k}"]
                row.update(mode=name,scope="weak" if weak else "all")
                for start in "ab":
                    cost,_=w.prices(case,start)
                    row["saving_ms_"+start]=float(cost[t]@delta)
                turn=a[:,0]==t
                row.update(all_anchor_gains=int(np.sum(turn&(match[m]>0)&(match[0]==0))),
                           all_anchor_losses=int(np.sum(turn&(match[m]==0)&(match[0]>0))))
                rows.append(row)
            print(case,name,"weak" if weak else "all",
                  *[sum(r[k] for r in trial) for k in ("rounds","accepted","all_anchor_gains","all_anchor_losses")],
                  *[round(sum(r["saving_ms_"+s] for r in trial),2) for s in "ab"])
    return rows


if __name__=="__main__":
    if not __debug__ or sha256(TOOL.read_bytes()).hexdigest()!=SHA:
        raise SystemExit("verify build and enable assertions")
    save("benchmarks/v257-votes.csv",evaluate("fixed")+evaluate("cache"))
