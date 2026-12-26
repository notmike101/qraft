"""Simulate whole-selection protection and FIFO under independent placement."""
from probekv150 import probes,keys,Path,np

def replay(order, runs, cap):
    owner = order[-cap:].copy()
    pos = np.full(37628,-1,np.int32)
    pos[owner]=np.arange(cap)
    pos[37500:]=cap
    cursor=0
    steps=np.arange(512)
    age=np.zeros(cap+1,np.int32)
    step=0
    for run in runs:
        missed=[]
        for ids in run:
            step+=1
            slots=pos[ids]
            age[slots[slots>=0]]=step
            absent=ids[slots<0]
            missed.append(len(absent))
            if len(absent):
                window=(steps+cursor)%cap
                victim=window[age[window]!=step][:len(absent)]
                assert len(victim)==len(absent)
                pos[owner[victim]]=-1
                owner[victim]=absent
                pos[absent]=victim
                cursor=(victim[-1]+1)%cap
        yield sum(missed),max(missed),np.count_nonzero(missed)

if __name__=="__main__":
    q=probes(Path("results/v4-qprobe"))
    runs=[np.fromfile(p,np.int32).reshape(-1,5440)[:,320:].reshape(-1,10,512)
          for p in sorted(Path("results/v2-interleave").glob("access-*"))]
    assert len(runs)==6
    for i in range(2,10):
        x=keys(i)
        scores=np.maximum(q[512::4,i].reshape(-1,128)@x.T,0).reshape(-1,4,len(x)).sum(1).mean(0)
        scores[:512]=10000
        scores[-512:]=10001
        order=np.argsort(scores,kind="stable")
        values=list(replay(order,[r[:,i] for r in runs],12000))
        print(i,"misses, peak, nonempty",values,flush=True)
        if i==2: total=np.zeros((6,3),np.int64)
        total+=values
    print(total,"KV MB/step",8192*total[:,0]/1e6/np.array([len(r) for r in runs]))