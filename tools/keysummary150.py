"""Estimate query-independent page priorities. Trace IDs are only used for evaluation."""
import numpy as np
from pathlib import Path

def keys(layer):
    path=Path("results/prefix-150000.bin")
    magic,version,length,state=map(int,np.fromfile(path,np.int32,4))
    assert (magic,version,length)==(0x51464b56,1,150000)
    n=length//4
    offset=16+length*4+state+248320*4+(length*2048+n*256)*layer+length*2048
    return np.fromfile(path,np.float16,n*128,offset=offset).reshape(-1,128).astype(np.float32)


def scores(x):
    local=x.reshape(-1,250,128)
    per=(local-local.mean(1,keepdims=True)).reshape(-1,128)
    center=x-x.mean(0)
    norm=lambda t:np.sum(np.square(t),1)
    def leverage(t):
        y=t@np.linalg.inv(t.T@t+.001*np.eye(128,dtype=np.float32))
        return np.sum(t*y,axis=1)
    return {"norm":norm(x),"mean":norm(center),"local":norm(per),"leverage":leverage(center),
            "local-inverse":leverage(per),"tails":(np.abs(x)>1.5).sum(1),
            "angular":norm(center[:,:64]),"other":norm(center[:,64:])}


if __name__=="__main__":
    a=np.fromfile('results/v2-interleave/access-0',np.int32).reshape(-1,5440)[:,320:].reshape(-1,10,512)
    for l in range(10):
        touched=np.bincount(a[:,l].ravel(),minlength=37500)[:37500]>0
        def recall(s):
            idx=np.argsort(-s)
            return "/".join(str(touched[idx[:k]].sum()) for k in (8000,16000))
        print(l,touched.sum(),{k:recall(s) for k,s in scores(keys(l)).items()})
