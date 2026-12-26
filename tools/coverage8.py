"""Offline sensitivity to confidence and width. Never consumed by inference."""
import csv
import statistics
import sys
from pathlib import Path
from collections import Counter
from draft150 import parse,stats

root=Path('results')
def read(size):
    samples=[[] for _ in range(6)]
    with (root/f'v8-stats-{size}.csv').open(encoding='utf-8-sig') as f:
        for row in csv.reader(f):
            seed,i,length=map(int,row[:3])
            p=list(map(float,row[3:]))
            assert 16<=seed<=21 and len(samples[seed-16])==i and len(p)==7
            assert 0<=length<=7 and all(0<=x<=1 for x in p)
            samples[seed-16].append((length,p))
    assert list(map(len,samples))==[379,482,348,283,364,269]
    return samples

def score(samples,exponent,costs):
    counts=Counter()
    for sample in samples:
        pos=0
        while pos<len(sample):
            hit,p=sample[pos]
            exp=surv=1
            score=1/costs[1]
            b=1
            for k,v in enumerate(p,2):
                surv*=v**exponent
                exp+=surv
                if k in costs and exp/costs[k]>score:
                    score=exp/costs[k]
                    b=k
            counts[b]+=1
            pos+=min(b,hit+1)
    return counts

if __name__=="__main__":
    for f in sorted(root.glob('v8-prompt-*.txt')):
        print(*stats(f.stem,parse(f)))
    old={1:11,2:15,4:20,8:31}
    # Teacher-forced median plus overhead. Single-position uses the
    # single-token control as a lower cost proxy. Counts are predictions.
    observed={1:9.55,2:13.21,4:17.68,8:27.35}
    for size in [65536,81920]:
        samples=read(size)
        print('draft rows',size)
        for k in range(7):
            reached=[(m>k,p[k]) for sample in samples for m,p in sample if m>=k]
            print('depth',k+1,'eligible',len(reached),'match vs confidence',*[round(statistics.mean(x),3) for x in zip(*reached)])
        for label,costs in [('old',old),('measured',observed)]:
            for a in [.5,.75,1.,1.25,1.5,2.]:
                counts=score(samples,a,costs)
                print(label,a,'widths',*[counts[b] for b in observed],'estimated seconds',round(sum(observed[b]*n for b,n in counts.items())/1000,4))
