"""Offline study of prompt-only placement using captured routing IDs for cost evaluation."""
import numpy as np,pathlib
from locality import weights
p=pathlib.Path('results/prefix-150000.bin')
hist=np.fromfile(p,dtype=np.int32,count=40*256,offset=p.stat().st_size-40968).reshape(40,256)
assert (hist.sum(axis=1)==1200000).all()
trials=[np.fromfile(f,np.int32).reshape(-1,5440)[:,:320].reshape(-1,40,8) for f in sorted(pathlib.Path('results/v2-interleave').glob('access-*'))]
assert len(trials)==6
def reserve(capacity,policy):
    budget=int(weights.sum()*256-1900544*256*capacity)
    mean=int(budget/weights.sum())
    if policy=='uniform':return np.full(40,mean)
    if policy=='rank':
        counts=np.sort(hist,axis=1)[:,::-1]
        slots=np.full(40,144)
        remaining=budget-slots@weights
        for _,l in sorted([(-counts[l,j],l) for l in range(40) for j in range(144,256)]):
            if remaining>=weights[l]:
                slots[l]+=1
                remaining-=weights[l]
        return slots
    if policy=='diversity':
        occupied=np.count_nonzero(hist,axis=1)
        slots=np.clip(np.floor(mean+.4*(occupied-(occupied@weights)/weights.sum())),144,256).astype(int)
        return slots
def sim(slots,decay):
    v=hist.astype(np.float32)*256/1200000
    resident=np.argsort(np.argsort(-v,axis=1,kind='stable'),axis=1)<slots[:,None]
    k=np.arange(40)[:,None]
    out=[]
    for requests in trials:
        total=0
        for a in requests:
            v*=decay
            v[k,a]+=1
            miss=~resident[k,a]
            rows,columns=np.nonzero(miss)
            total+=weights[rows].sum()
            if not len(rows):continue
            resident[k,a]=False
            for l in np.unique(rows):
                n=(rows==l).sum()
                idx=np.argsort(np.where(resident[l],v[l],np.inf),kind='stable')[:n]
                resident[l,idx]=False
            resident[k,a]=True
        out.append(round(float(total/len(requests)/1e6),3))
    return out
if __name__ == '__main__':
    for h in [9,8]:
        for mode in ['uniform','rank','diversity']:
            slots=reserve(h,mode)
            print(h,mode,slots.min(),slots.max(),slots@weights)
            for decay in [.985,.995,.999,1.]:
                print(decay,sim(slots,decay),flush=True)
