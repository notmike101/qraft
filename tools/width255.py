"""Causal width replay on the actual Q5_K_M anchors. No diagnostic data enters inference."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from replay62 import COST, WIDTHS, schedule
from storage226 import save

ROOT=Path("results")
TOOL=Path("build/legacy254/proposal_replay.exe")
EXE="0af68d0b5247e2ecad4e607dc53b5a6d1188e036c725332cb0427aabdd4c0b78"


def audit(case):
    prefix="audit255-"+case+"-a"
    folder=ROOT/prefix
    ref=ROOT/("fade250-"+case+"-a")
    def info(p):
        j=json.loads((p/"identity.json").read_text())
        assert j["code"]==0 and j["sha256"]==EXE
        return [v for v in j["args"][1:] if not v.endswith("-inputs")]
    args=info(folder)
    def source(flag,ext):
        file=ROOT/(prefix+"-"+ext)
        i=args.index(flag)
        assert Path(args[i+1])==file
        del args[i:i+2]
        return file
    draw=source("--audit-draws","draws.csv")
    choices=source("--audit-choices","choices.bin")
    assert args==info(ref)
    if case=="cache":
        # The chat harness records the original history and all live tool
        # inputs, whereas only the fixed harness prints prompt IDs.
        def inputs(label):
            path=ROOT/(label+"-inputs")
            return {f.name:f.read_bytes() for f in path.iterdir() if f.is_file()}
        files=inputs(prefix)
        assert len(files)==20 and files==inputs(ref.name)
    else:
        assert any(s.startswith("prompt_ids ") for s in (folder/"log.txt").read_text().splitlines())
    assert (folder/"out.txt").read_bytes()==(ref/"out.txt").read_bytes()
    assert draw.read_bytes()==(ROOT/f"audit249-{case}-a-draws.csv").read_bytes()
    keys=("generated_ids ","prompt_ids ","cached=","agent_done=","widths_123468 ","bank_steps=","kv_misses=")
    def signature(p):
        lines=(p/"log.txt").read_text().splitlines()
        assert "age_on_append=1" in lines and "prompt_gdn_q6=1" in lines and "panel_gdn_q6=1" in lines
        return [s for s in lines if s.startswith(keys)]
    sig=signature(folder)
    assert sig==signature(ref)
    turns=[list(map(int,s.split()[1:])) for s in sig if s.startswith("generated_ids ")]
    a=np.loadtxt(draw,delimiter=",",usecols=range(14))
    assert [len(t) for t in turns]==[int((a[:,0]==i).sum()) for i in range(len(turns))]
    frames=choices.read_bytes()
    assert len(frames)==(5+26624)*4+len(a)*36752
    actual=np.ndarray((len(a),3),dtype="<i4",buffer=frames,offset=(5+26624)*4,strides=(36752,4))
    assert np.array_equal(a[:,:2],actual[:,:2])
    assert actual[:,2].tolist()==[tok for t in turns for tok in t]
    binary=TOOL if TOOL.exists() else Path("build/q5m256/proposal_replay.exe")
    assert sha256(binary.read_bytes()).hexdigest() in {
        "2694a3d723fe2add31737b3cbe8bf65b310d8da60a319337d81fc34f601868d3",
        "2b852d68aebecdb452996f80518496a8cf57ead5fbc4b95348e23407aee86978",
    }
    head=folder/"ranks.csv"
    cache=folder/"reuse.csv"
    if not head.exists():
        subprocess.run([binary,choices,head],stdout=subprocess.DEVNULL,check=True)
    if not cache.exists():
        with cache.open("xb") as f:
            subprocess.run([binary,choices,"reuse"],stdout=f,check=True)
    rank=np.loadtxt(head,delimiter=",")
    assert np.array_equal(rank[:,:2],a[:,:2])
    u=rank[:,2:9]
    stale=np.loadtxt(cache,delimiter=",")
    ix=np.flatnonzero(a[:,1]==0)[stale[:,0].astype(int)]+stale[:,1].astype(int)
    gap=stale[:,2].astype(int)
    assert np.all((gap>0)&(gap<7)) and np.all(a[ix,0]==a[ix+gap,0])
    assert len(np.unique(ix*7+gap))==len(stale)==6*len(a)-21*len(turns)
    skip=np.zeros((len(a),7),bool)
    skip[ix+gap,gap]=schedule(stale[:,4::2],u[ix+gap],250,.5)==1
    skip &= ((a[:,2]>=0)&(a[:,2]<.75)&(u[:,0]>.5))[:,None]
    digest=dict(case=case,exe=EXE,choices=sha256(frames).hexdigest(),draws=sha256(draw.read_bytes()).hexdigest(),
                output=sha256((folder/"out.txt").read_bytes()).hexdigest(),positions=len(a))
    return a,u,skip,digest


def prices(case,suffix):
    log=(ROOT/f"fade250-{case}-{suffix}"/"log.txt").read_text().splitlines()
    def rows(key):
        return [dict(re.findall(r"(\w+)=([0-9.]+)",s)) for s in log if s.startswith(key)]
    tail=rows("tail_skips ")
    runs=rows("run=")
    costs=np.zeros((len(tail),9))
    for r in rows("width_cost "):
        t,w,n=int(r["run"]),int(r["width"]),int(r["rounds"])
        ms=float(r["total_ms"])
        if w==1:
            n-=int(tail[t]["count"])
            ms-=float(tail[t]["elapsed_ms"])
            if int(tail[t]["count"]):
                costs[t,0]=float(tail[t]["elapsed_ms"])/int(tail[t]["count"])
        assert n>0
        costs[t,w]=ms/n
    # If a policy introduces a skip where none occurred, use within-start
    # median savings from turns that actually observed both kinds of scalar.
    measured=costs[:,0]>0
    assert measured.any() and np.all(costs[:,WIDTHS]>0)
    credit=np.median(costs[measured,1]-costs[measured,0])
    costs[~measured,0]=costs[~measured,1]-credit
    return costs,runs


def choose(p,u,mode):
    plain=p**1.5
    old=(p+(u<p))*.5*np.sqrt(p)
    def policy(chance,factor=1.):
        expected=np.cumsum(np.cumprod(chance,axis=1),axis=1)
        values=np.column_stack((np.zeros(len(p)),expected))
        values-=.25*factor*np.asarray(COST[1:])
        values[:,[4,6]]=-np.inf
        return np.argmax(values,axis=1)+1
    if mode=="control":
        return policy(plain),policy(old)
    name,number=mode.split(":")
    v=float(number)
    if name=="rate":
        return policy(plain,v),policy(old,v)
    if name=="all":
        return policy((p*(1-v)+(u<p)*v)*np.sqrt(p)),policy(old)
    if name=="soft":
        # Account for uncertain draft-to-target agreement around the leader cutoff.
        q=np.clip(.5+(p-u)/v,0.,1.)
        return policy(plain),policy((p+q)*.5*np.sqrt(p))
    if name=="sharp":
        return policy(plain),policy((p*(1-v)+(u<p)*v)*np.sqrt(p))
    if name=="curved":
        return policy(plain),policy((p+(u<p))*.5*p**v)
    if name=="depth":
        # Only the first candidate has the actual preceding token as its input.
        q=old.copy()
        q[:,0]*=p[:,0]**v
        return policy(plain),policy(q)
    raise ValueError(name)


def simulate(case,a,u,skip,mode,*,alternative=None,weak_only=False):
    high,low=choose(a[:,5:12],u,mode)
    if alternative is not None:
        assert mode!="control" and np.array_equal(a[:,:2],alternative[:,:2])
        alt_high,low=choose(alternative[:,5:12],u,mode)
        if not weak_only:
            high=alt_high
    result=[]
    for t in range(int(a[-1,0])+1):
        begin,end=np.flatnonzero(a[:,0]==t)[[0,-1]]
        cap=1536 if case=="cache" else 512
        steps=np.zeros(9,int)
        last=-10
        position=rounds=accepted=rollbacks=0
        while position<=end-begin and position+1<cap:
            ix=begin+position
            gap=position-last
            weak=rounds>=16 and position*2<5*rounds
            allowed=position+8<=cap
            scalar=allowed and weak and gap<7 and skip[ix,gap]
            planned=(low if weak else high)[ix] if allowed else 1
            width=1 if scalar else planned
            if allowed and not scalar:
                last=position
            path=alternative if alternative is not None and (weak or not weak_only) else a
            keep=min(int(path[ix,3])+1,width)
            if mode=="control":
                assert planned==a[ix,4],(case,t,position,planned,a[ix,4])
                assert (-2 if scalar else width)==a[ix,12] and keep==a[ix,13],(case,t,position,width,keep,a[ix,12:14])
            steps[0 if scalar else width]+=1
            position+=keep
            rounds+=1
            accepted+=keep-1
            rollbacks+=keep<width
        assert position==end-begin+1 or (position==cap-1 and position==end-begin)
        result.append(dict(case=case,mode=mode,turn=t,rounds=rounds,accepted=int(accepted),rollbacks=int(rollbacks),
                           **{"n"+str(k):int(steps[k]) for k in [0]+WIDTHS}))
    return result


def modes():
    yield "control"
    for group,opts in (("rate",(.7,.85,1.15,1.3)),("all",(.25,.5,.75)),("soft",(.1,.25,.5,.75)),
                       ("sharp",(.25,.75,1.)),("curved",(0.,.25,.75,1.)),("depth",(-.5,-.25,.25,.5))):
        for opt in opts:
            yield group+":"+str(opt)


def tails(case,a,u):
    raw=np.loadtxt(ROOT/f"audit255-{case}-a"/"reuse.csv",delimiter=",")
    ix=np.flatnonzero(a[:,1]==0)[raw[:,0].astype(int)]+raw[:,1].astype(int)
    gap=raw[:,2].astype(int)
    pos=ix+gap
    p=raw[:,4::2]
    weak=schedule(p,u[pos],250,.5)==1
    for name,condition in (("scalar",weak),("rank",u[pos,0]>p[:,0]),("always",True)):
        for cutoff in (.75,1.01):
            for threshold in (0,.25,.5,.75,.9):
                s=np.zeros((len(a),7),bool)
                s[pos,gap]=(a[pos,2]>=0)&(a[pos,2]<cutoff)&(u[pos,0]>threshold)&condition
                yield f"{name}:{cutoff}:{threshold}",s


def study(case,tail=False):
    a,u,skip,digest=audit(case)
    ledger=[]
    for suffix in "ab":
        cost,runs=prices(case,suffix)
        options=tails(case,a,u) if tail else ((v,skip) for v in modes() if v!="control")
        for mode,matrix in [("control",skip),*options]:
            result=simulate(case,a,u,matrix,"rate:1" if tail and mode!="control" else mode)
            for r in result:
                r["mode"]=mode
            if mode=="control":
                original=result
            for i,row in enumerate(result):
                if mode=="control":
                    for field in ("rounds","accepted","rollbacks"):
                        assert row[field]==int(runs[i][field]),(row,field)
                delta=[row.get("n"+str(w),0)-original[i].get("n"+str(w),0) for w in range(9)]
                assert not delta[0] or cost[i,0]>0
                row.update(pricing=suffix,estimated_saved_ms=float(-cost[i]@delta))
                ledger.append(row)
            print(suffix,mode,round(sum(t["estimated_saved_ms"] for t in result),2),
                  sum(t["rounds"] for t in result),sum(t["accepted"] for t in result))
    return ledger,digest


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["fixed"],["cache"]):
        raise SystemExit("width255.py fixed|cache")
    case=sys.argv[1]
    rows,digest=study(case)
    extra,check=study(case,True)
    assert digest==check
    for name,data in (("",rows),("-audit",[digest]),("-tail",extra)):
        path=Path(f"benchmarks/v255-{case}{name}.csv")
        if path.exists():
            with path.open(newline="") as f:
                assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in data]
        else:
            save(path,data)
