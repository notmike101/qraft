"""Offline analysis of causal seven-position draft selection, never used in serving."""
from pathlib import Path
from collections import Counter
import numpy as np
from compare16 import process,signatures
from compare27 import live
from draws24 import read

DT=np.dtype([("seed","i4"),("pos","i4"),("anchor","i4"),("ids","i4",(7,16)),("base","i4",7),
             ("raw","f4",(7,16)),("scores","f4",(7,16,16))])
WIDTH=np.array([1,2,3,4,6,8])


def load():
    records=np.fromfile("results/v28-edges.bin",dtype=DT)
    assert len(records)==2131 and np.all(np.isfinite(records["scores"]))
    samples,_=read(False)
    paths=[]
    totals=Counter()
    counts=Counter()
    for label in live:
        folder,_=process(label)
        paths.append(signatures(folder,"generated_ids "))
        for line in signatures(folder,"width_cost "):
            r=dict(k.split("=") for k in line.split()[1:])
            totals[int(r["width"])]+=float(r["total_ms"])
            counts[int(r["width"])]+=int(r["rounds"])
    assert paths[0]==paths[1]==signatures(Path("results/v4-mixed-taps"),"generated_ids ")
    price=np.array([totals[w]/counts[w] for w in WIDTH])
    truth=np.full((len(records),7),-1,dtype=np.int32)
    sizes=[]
    for seed,line in enumerate(paths[0]):
        ids=np.array(list(map(int,line.split()[1:])))
        start=sum(sizes)
        n=len(ids)
        sizes.append(n)
        block=records[start:start+n]
        assert np.all(block["seed"]==seed) and np.array_equal(block["pos"],np.arange(n))
        assert np.array_equal(block["anchor"],ids)
        for j in range(7):
            truth[start:start+n-1-j,j]=ids[j+1:]
    return records,price,truth,sizes,[r for chunk in samples for r in chunk]


def choose(rows,scale=1.,discount=0.,method="expected",temperature=1.):
    # Each row is scored entirely from draft candidate IDs and predecessor
    # scores available after one proposal call. No future target is an input.
    logits=rows["scores"].astype(np.float64)
    if scale!=1:
        raw=rows["raw"].astype(np.float64)[:,:,None,:]
        logits=raw+scale*(logits-raw)
    prob=np.exp((logits-logits.max(axis=3,keepdims=True))/temperature)
    prob/=prob.sum(axis=3,keepdims=True)
    n=len(rows)
    score=np.zeros((n,16))
    actions=np.empty((n,7,16),dtype=np.int32)
    for t in reversed(range(7)):
        if method=="viterbi":
            q=np.log(prob[:,t])+discount*score[:,None,:]
        else:
            q=prob[:,t]*(1+discount*score[:,None,:])
        actions[:,t]=q.argmax(axis=2)
        score=q.max(axis=2)
    prev=np.zeros(n,dtype=np.int32)
    ix=np.arange(n)
    candidate=np.empty((n,7),dtype=np.int32)
    conf=np.empty((n,7))
    for t in range(7):
        current=actions[ix,t,prev]
        candidate[:,t]=rows["ids"][ix,t,current]
        conf[:,t]=prob[ix,t,prev,current]
        prev=current
    return candidate,conf


def evaluate(price,truth,sizes,proposal,exponent=1.5,rate=225):
    ids,p=proposal
    hit=np.cumprod(ids==truth,axis=1).sum(axis=1)
    expected=np.column_stack((np.ones(len(p)),np.cumprod(p**exponent,axis=1))).cumsum(axis=1)
    # Keep frozen scheduling prices separate from measured per-width elapsed time.
    configured=np.array([9.9,12.,14.1,15.8,19.8,23.6])
    widths=WIDTH[(expected[:,WIDTH-1]-configured*rate/1000).argmax(axis=1)]
    cost=dict(zip(WIDTH,price))
    times=[]
    counts=Counter()
    accepted=pos=0
    for n in sizes:
        stop=pos+n
        ms=0.
        while pos<stop:
            w=widths[pos]
            k=min(w,hit[pos]+1)
            ms+=cost[w]
            counts[w]+=1
            accepted+=k-1
            pos+=k
        assert pos==stop
        times.append(ms)
    return hit,widths,np.array(times),sum(counts.values()),accepted


def main():
    rows,price,truth,sizes,old=load()
    base=choose(rows)
    assert np.array_equal(base[0],rows["base"])
    h,w,control,rounds,accepted=evaluate(price,truth,sizes,base)
    print("control comparison, matched counts, widths",np.sum(h==[a[1] for a in old]),
          np.sum(w==[a[2] for a in old]),"rounds",rounds,"accepted",accepted)
    print("mismatches",np.flatnonzero(h!=[a[1] for a in old]),np.flatnonzero(w!=[a[2] for a in old]))
    print("Modeled ms by width",price)
    def test(name,proposal):
        hits,widths,time,n,ok=evaluate(price,truth,sizes,proposal)
        print(name,"longer",sum(hits>h),"shorter",sum(hits<h),"prefixes",sum(hits),
              "rounds",n,"accepted",ok,"modeled",round(2125000/time.sum(),3),
              "per-seed ms change",np.round(time-control,2).tolist())
    test("base",base)
    for scale in (0.,.5,.75,.875,1.125,1.25,1.5,2.):
        test(f"scale={scale}",choose(rows,scale=scale))
    for t in (.8,.9,1.1,1.2):
        test(f"temperature={t}",choose(rows,temperature=t))
    for mode in ("expected","viterbi"):
        for discount in (.25,.5,.75,1.):
            test(f"{mode} discount={discount}",choose(rows,discount=discount,method=mode))


if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    main()
