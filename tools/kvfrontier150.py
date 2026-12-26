"""Estimate whether layer-specific prompt KV budgets can pay for more experts."""
from pathlib import Path
from collections import OrderedDict
import numpy as np
from shared150 import shared,weights


def costs(cap,active):
    slots=np.zeros(10,dtype=int)
    slots[:]=37500
    slots[active:]=cap
    return slots


def resident_misses(rows,capacity,tail):
    prefix=capacity-tail
    cache=OrderedDict.fromkeys(range(prefix))
    cache.update(OrderedDict.fromkeys(range(37500-tail,37500)))
    out=[]
    for run in rows:
        misses=0
        for keys in run:
            for key in keys:
                if key>=37500:continue
                if key in cache:cache.move_to_end(key)
                else:
                    cache[key]=None
                    misses+=1
            while len(cache)>capacity:cache.popitem(last=False)
        out.append(misses)
    return out


def main():
    runs=[np.fromfile(p,np.int32).reshape(-1,5440)[:,320:].reshape(-1,10,512)
          for p in sorted(Path("results/v2-interleave").glob("access-*"))]
    assert len(runs)==6
    prior=np.fromfile("results/v4-answers/routing.bin",np.int32)
    p=prior[3:].reshape(40,256)/(8*prior[2])
    lengths=np.array([len(r) for r in runs])
    priortraffic={}
    profiles={}
    for cap in [37500,30000,24000,18000,12000,8000,5000]:
        for i in range(10):
            tokens=[r[:,i].tolist() for r in runs]
            profiles[i,cap]=np.array(resident_misses(tokens,cap,cap- min(cap//2,512)))
        for first in [0,2,3]:
            slots=costs(cap,first)
            extra=int(((37500-slots)*8192).sum()//weights.sum())
            if extra not in priortraffic:
                priortraffic[extra]=np.array(shared(215+extra,.999,16,p,p,True))
            expert=priortraffic[extra]
            kv=sum(profiles[i,x] for i,x in enumerate(slots))*8192/lengths/1e6
            print(f"KV cap {cap} from layer {first} extra {extra} first {expert[0]:.3f} + {kv[0]:.3f} = {(expert+kv)[0]:.3f} warm pooled {np.average((expert+kv)[1:],weights=lengths[1:]):.3f}",flush=True)


if __name__=="__main__":
    main()
