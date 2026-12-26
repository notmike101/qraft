"""Compare KV placement policies using only independent generation queries.
Keep the evaluation access sequences out of every priority calculation.
"""
from pathlib import Path
import numpy as np
from keysummary150 import keys
import json


def probes(folder):
    ident=json.loads((folder/"identity.json").read_text())
    args=ident["args"]
    assert ident["code"]==0 and "--occupied" not in args and "--bench-load" not in args
    lines=(folder/"log.txt").read_text().splitlines()
    length=len(next(l for l in lines if l.startswith("prompt_ids ")).split())-1
    q=np.fromfile(folder/"head.index0",np.float32).reshape(-1,10,4,128)
    assert np.isfinite(q).all() and 1021<=len(q)<=1024
    angle=(150000-length)*np.power(1e7,-np.arange(32)/32)
    co=np.cos(angle).astype("f")
    si=np.sin(angle).astype("f")
    a=q[:,:,:,:32].copy()
    b=q[:,:,:,32:64].copy()
    q[:,:,:,:32]=co*a-si*b
    q[:,:,:,32:64]=si*a+co*b
    return q


def score(x,q):
    z=q.reshape(-1,128)@x.T
    np.maximum(z,0,out=z)
    vals=z.reshape(-1,4,len(x)).sum(axis=1)
    top=np.partition(vals,-512,axis=1)[:,-512:]
    return vals/np.maximum(top.min(1,keepdims=True),1e-6)


def priority(layer,q):
    x=keys(layer)
    t=score(x,q[512::2,layer])
    scores={"recent":np.arange(len(x),dtype=np.float32),
            "prompt":score(x,q[:512:4,layer]).max(0),
            "max":t.max(0),
            "average":t.mean(0),
            "soft":np.mean(np.exp(12*(t-1)),0),
            "first":t[:32].max(0)}
    for name,v in scores.items():
        assert np.isfinite(v).all()
        v[:512]=10000
        v[-512:]=10001
    return {k:np.argsort(v,kind="stable") for k,v in scores.items()}


def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--write",type=Path,help="Export 128 generation probes per layer")
    ap.add_argument("--source",type=Path,default=Path("results/v4-qprobe"))
    args=ap.parse_args()
    q=probes(args.source)
    if args.write:
        z=q[512:1024:4].transpose(1,0,2,3)
        assert z.shape==(10,128,4,128) and np.isfinite(z).all()
        with args.write.open("xb") as f:
            np.array([0x514b5634,1,37500,128],"<i4").tofile(f)
            z.astype("<f4").tofile(f)
        return
    # Only the evaluation mode reads expert and attention access traces.
    from shared150 import shared,weights
    trials=[np.fromfile(p,np.int32).reshape(-1,5440)[:,320:].reshape(-1,10,512)
            for p in sorted(Path("results/v2-interleave").glob("access-*"))]
    lengths=np.array([len(t) for t in trials])
    h=np.fromfile("results/v4-answers/routing.bin",np.int32)
    p=h[3:].reshape(40,256)/(8*h[2])
    orders=[priority(l,q) for l in range(10)]
    # Any prompt page outside the initial cache needs at least one transfer.
    # This lower bound deliberately excludes re-fetches after eviction.
    seen=[np.bincount(trials[0][:,i].ravel(),minlength=37500)[:37500]>0 for i in range(10)]
    for first in (2,3):
        for cap in (7000,9500,12000,16000,20000):
            n=((37500-cap)*(10-first)*8192)//int(weights.sum())
            e=shared(215+n,.999,16,p,p,True)
            print(first,cap,"extra",n,"expert",e[0],"min total MB/step",end=" ")
            for name in orders[0]:
                cold=sum(seen[l][orders[l][name][:-cap]].sum() for l in range(first,10))
                print(name,round(cold*8192/1e6/lengths[0]+e[0],3),end=" ")
            print(flush=True)


if __name__=="__main__":
    main()