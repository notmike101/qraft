"""Evaluate causal heat transitions without passing observed routes to inference."""
import sys

import numpy as np

from demand21 import farthest
from known264 import load
from residency249 import capacities, replay
from storage226 import save

def boundaries(seq,cap,prior,prompt,entry=.125,leave=.125,history=0.,answer=0.,source=0.,forget=.999,credit=1.,cap_hits=8,penalty=0.,response_decay=.999):
    rank=np.argsort(np.argsort(-prior,axis=1,kind="stable"),axis=1)
    resident=rank<cap[:,None]
    heat=np.float32(256*prior)
    prev=[np.zeros_like(heat),np.zeros_like(heat)]
    misses=np.zeros((len(seq),40),np.int64)
    affected=np.zeros_like(misses)
    for phase,part in enumerate(seq):
        known=phase%2==0
        if phase>=2:
            prev[(phase-1)%2]=heat.copy()
            heat*=np.float32(entry if known else leave)
            heat+=prev[phase%2]*np.float32(history if known else answer)
            if known:
                heat+=np.float32(source*prompt)
        decay=float(np.float32(forget if known else response_decay))
        for demand in part:
            active=demand>0
            cold=active & ~resident
            score=np.minimum(demand,cap_hits)
            heat=np.float32(heat.astype(float)*decay+score)
            if credit!=1.:
                heat[cold]-=np.float32(1.-credit)*score[cold]
            faults=cold.sum(axis=1)
            misses[phase]+=faults
            affected[phase]+=faults>0
            for l in np.flatnonzero(faults):
                free=resident[l]&~active[l]
                drop=np.argsort(np.where(free,heat[l],np.inf),kind="stable")[:faults[l]]
                assert free[drop].all()
                if penalty:
                    heat[l,drop]*=np.float32(1.-penalty)
                resident[l,drop]=False
                resident[l]|=active[l]
    return misses,affected


def configs():
    yield "base",{}
    for k,vals in (("entry",[.015625,.0625,.25]),("leave",[.015625,.0625,.25]),
                   ("history",[.0625,.25,.5,1]),("answer",[.0625,.25,.5,1]),
                   ("source",[32,128,512,2048]),("forget",[.99,.97,.95])):
        for v in vals:
            yield f"{k}-{v}",{k:v}
    for v,w in ((.5,.0625),(.25,.0625),(.25,.125)):
        yield f"both-{v}-{w}",dict(history=v,answer=w)
    for v,w in ((.25,128),(.5,128),(.5,32)):
        yield f"prior-{v}-{w}",dict(history=v,source=w)
    common=dict(entry=.0625,history=.25)
    yield "input",common
    for k,vals in (("credit",[0,.25,.5,.75,1.5,2,4]),("penalty",[.25,.5,1]),
                   ("cap_hits",[1,2]),("response_decay",[.998,.995,.99,.985])):
        for v in vals:
            yield f"input-{k}-{v}",dict(common,**{k:v})


def capacity_screen(seq,cap,prior,prompt):
    costs=np.full(40,2301952)
    rows=[]
    for k,vals in (("prompt",[0,.01,.03,.0625,.125,.25,.5,1]),
                   ("front",[.1,.2,.3,.5,1,2]),("back",[.1,.2,.3,.5,1,2])):
        for v in vals:
            by_depth=1+np.arange(40)[:,None]/40*v
            q=prior+prompt*v if k=="prompt" else prior/by_depth if k=="front" else prior*by_depth
            alloc=capacities(q,costs,int(cap.sum())*2301952,160)
            assert alloc.sum()==cap.sum()
            m,a,_=replay(seq,alloc,prior,.999,False,False,0,.125,2)
            rows.append(dict(priority=k,factor=v,moved=np.abs(alloc-cap).sum()//2,
                             input_misses=m[::2].sum(),verify_misses=m[1::2].sum(),
                             total=m.sum(),affected=a.sum()))
    save("benchmarks/v264-capacity.csv",rows)


def screen(seq,cap,prior,prompt):
    ref,affected,_=replay(seq,cap,prior,.999,False,False,0,.125,2)
    assert list(ref.sum(1))==[0,3764,2089,1901,1659,1651,1617,3511]
    oracle=farthest(seq,cap,prior,0)
    rows=[]
    by_layer=[]
    for name,options in configs():
        misses,hits=boundaries(seq,cap,prior,prompt,**options)
        if name=="base":
            assert np.array_equal(ref,misses) and np.array_equal(affected,hits)
        if name in ("input","base"):
            for phase,counts in enumerate(misses):
                for l,n in enumerate(counts):
                    by_layer.append(dict(policy=name,turn=phase//2,stage="verify" if phase%2 else "input",
                                         layer=l,slots=cap[l],misses=n,affected=hits[phase,l],
                                         oracle=oracle[phase,l]))
        rows.append(dict(policy=name,**{f"phase{i}":n for i,n in enumerate(misses.sum(1))},
                         input_misses=misses[::2].sum(),verify_misses=misses[1::2].sum(),
                         total=misses.sum(),affected=hits.sum()))
    save("benchmarks/v264-phases.csv",rows)
    save("benchmarks/v264-layers.csv",by_layer)
    print(len(rows),"policies, oracle",oracle.sum(),flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    {"screen":screen,"capacity":capacity_screen}[sys.argv[1]](*load())
