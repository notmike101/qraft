"""Offline only. Evaluate conditioning width on a copy of the sampler state."""
from coverage8 import read
from pathlib import Path
from collections import Counter
import csv
from statistics import mean

data=read(65536)
draws=[[] for _ in data]
with Path('results/v9-draws.csv').open() as f:
    for s,i,u in csv.reader(f):
        t=draws[int(s)-16]
        assert len(t)==int(i)
        t.append(float(u))
assert all(len(t)==520 for t in draws)
cost={1:9.45,2:12.35,4:16.4,8:25.3}
def result(a,h,mix):
    times=[]
    counts=Counter()
    for stream,unif in zip(data,draws):
        i=0
        t=0.
        while i<len(stream):
            m,p=stream[i]
            best,b=1./cost[1],1
            exp=surv=1.
            for j,v in enumerate(p):
                # Blend a model of argmax agreement with a forecast that
                # the same uniform draw lies inside the target's top bin.
                u=unif[i+1+j]
                f=max(.0,min(1.,.5+(v-u*.95)/h))
                surv*=v**a*(1-mix+mix*f)
                exp+=surv
                if j+2 in cost and exp/cost[j+2]>best:
                    best,b=exp/cost[j+2],j+2
            counts[b]+=1
            t+=cost[b]
            i+=min(b,1+m)
        times.append(t)
    return times,counts
for j in range(0,10):
    records=[(v[k],u[i+1+k],k<m) for stream,u in zip(data,draws) for i,(m,v) in enumerate(stream)
             for k in range(min(7,m+1,len(stream)-i)) if int(10*u[i+1+k])==j and v[k]<.95]
    print('draw decile',j,len(records),*[round(mean(x),4) for x in zip(*records)])
base=result(1.5,1,0)[0]
for a in [1.,1.25,1.5,2.]:
    for h,mix in [(1,0),(.15,.5),(.25,.5),(.5,.5),(.5,.75),(.75,1.)]:
        times,n=result(a,h,mix)
        print('exponent',a,'spread',h,'blend',mix,'ms',round(sum(times),1),
              'better seeds',sum(x<y for x,y in zip(times,base)),'widths',*[n[k] for k in cost])
