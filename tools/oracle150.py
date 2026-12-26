"""Diagnostic lower cost for adaptive width under measured median costs.

The oracle sees future match lengths. No oracle result may be used for inference.
This is a sensitivity study, not a bound on other algorithms or on hardware.
"""
from pathlib import Path
from collections import Counter
import csv
import re
import statistics
import sys

root=Path('results')
log=(root/(sys.argv[1]+'.log')).read_text(encoding='utf-8-sig')
cost={1:1000/152.67543035611448}
source=sys.argv[2] if len(sys.argv)>2 else 'v5-coupled'
arm=int(sys.argv[3]) if len(sys.argv)>3 else 1
assert arm in (0,1)
print('cost log',sys.argv[1],'arm',arm,'offline lengths',source)
for b in (2,4,8):
    vals=[float(x) for x in re.findall(fr'width={b} arm={arm} ms=([0-9.]+)',log)]
    assert len(vals)==4
    cost[b]=statistics.median(vals)
print('median ms for available widths',cost)
proposals={}
if source.endswith('.csv'):
    with (root/source).open(encoding='utf-8-sig') as f:
        for seed,offset,length,*confidence in csv.reader(f):
            hits=proposals.setdefault(seed,[])
            assert int(offset)==len(hits) and 0<=int(length)<=7 and len(confidence)==7
            hits.append(int(length))
else:
    for line in (root/(source+'.txt')).read_text(encoding='utf-8-sig').splitlines():
        start,seq=line.split(' prefix ')
        seed,temp=start.split()[:2]
        if temp=='temp=0.00':
            proposals[seed]=list(map(int,seq.split()))
assert len(proposals)==6 and sum(map(len,proposals.values()))==2125

def best(matches,draft):
    n=len(matches)
    ms=[0.]*(n+1)
    plan=[None]*n
    for i in range(n-1,-1,-1):
        # Correct the first mismatch or append the bonus, capped at EOS.
        options=[]
        for b in cost:
            j=min(n,i+b,i+1+matches[i])
            options.append((cost[b]+(draft if b>1 else 0)+ms[j],b,j))
        ms[i],b,j=min(options)
        plan[i]=(b,j)
    histogram=Counter()
    i=0
    while i<n:
        b,i=plan[i]
        histogram[b]+=1
    return ms[0],histogram

for draft in (0.,1.,2.25,4.1):
    duration=0.
    choices=Counter()
    for matches in proposals.values():
        t,h=best(matches,draft)
        choices+=h
        duration+=t
    rate=2125000/duration
    print('assumed draft ms',draft,'oracle tok/s',round(rate,3),'rounds by width',dict(sorted(choices.items())),
          'time reduction still needed %',round(100*(1-rate/305.351),2))