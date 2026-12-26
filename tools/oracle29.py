"""Measure how much a hypothetical perfect schedule could save. Never used in generation."""
from collections import Counter
import sys
from draws24 import read,WIDTHS
from compare16 import process,signatures

def costs(labels):
    counts=Counter()
    timing=Counter()
    for label in labels:
        folder,meta=process(label)
        for line in signatures(folder,"width_cost "):
            r=dict(k.split("=") for k in line.split()[1:])
            w=int(r["width"])
            counts[w]+=int(r["rounds"])
            timing[w]+=float(r["total_ms"])
    return {w:timing[w]/counts[w] for w in WIDTHS}

def simulate(sample,cost,limit,mode):
    n=len(sample)-int(len(sample)==limit)
    dp=[0.]*(n+1)
    for i in reversed(range(n)):
        _,hit,chosen,p=sample[i]
        candidates=WIDTHS if i+8<=limit else (1,)
        if mode=="actual":
            candidates=(chosen,)
        dp[i]=min(cost[w]+dp[min(n,i+min(w,hit+1))] for w in candidates)
    return dp[0]

def bounds(agent,labels):
    samples,_=read(agent)
    price=costs(labels)
    count=[len(s)-1 for s in samples]
    print(labels,"measured prices",price)
    for name in ("actual","ideal","ideal-no-draft"):
        p={w:c-(2. if name=="ideal-no-draft" else 0) for w,c in price.items()}
        times=[simulate(s,p,1536 if agent else 512,name) for s in samples]
        print(name,"modeled",round(1000*sum(count)/sum(times),3),"per stream",[round(1000*c/t,2) for c,t in zip(count,times)])

if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    bounds(False,["v4-v28-live-bias-a","v4-v28-live-bias-b"])
    bounds(True,["agent28-bias"])
