"""Optimistic offline limits for reusing the same draft. No predictions exported."""
from coverage8 import read
from pathlib import Path
from collections import Counter


def costs():
    rows=Counter()
    times=Counter()
    for tag in "ab":
        for line in Path(f"results/v4-v20-live-joint-{tag}/log.txt").read_text().splitlines():
            if not line.startswith("width_cost "): continue
            item=dict(k.split("=") for k in line.split()[1:])
            w=int(item["width"])
            rows[w]+=int(item["rounds"])
            times[w]+=float(item["total_ms"])
    assert sum(rows.values())==1092
    return {w:times[w]/rows[w] for w in sorted(rows)}


def oracle(sample,prices):
    # Perfect knowledge of stopping position and best allowed suffix at each
    # position, still requiring the target model to score every proposed row.
    dp=[0.]*(len(sample)+1)
    for i in reversed(range(len(sample))):
        m=sample[i][0]
        dp[i]=min(c+dp[min(len(sample),i+min(m+1,w))] for w,c in prices.items())
    return dp[0]


if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    samples=read(65536)
    prices=costs()
    print("phase prices (ms)",prices)
    for name,skip,save in (("same draft",0,0),("skip all scalar drafts",2.18,0),
                           ("free draft",0,2.18)):
        p={w:c-save-(skip if w==1 else 0) for w,c in prices.items()}
        elapsed=[oracle(sample,p) for sample in samples]
        print(name,"optimistic tok/s pooled", round(1000*sum(map(len,samples))/sum(elapsed),2),
              "per stream",*[round(1000*len(s)/t,2) for s,t in zip(samples,elapsed)])
    print("Archived trajectories, average prices, perfect foreknowledge, no terminal EOS cost. Diagnostic only.")
