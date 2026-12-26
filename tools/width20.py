"""Offline sensitivity only. No future matches or answers go to inference."""
from collections import Counter
from coverage8 import read
from pathlib import Path
import statistics
import re


def prices(tag):
    raw=Path("results",tag+".log").read_text(encoding="utf-8-sig")
    cost={}
    for w in (1,2,3,4,6,8):
        samples=re.findall(fr"pass=[0-5] width={w} ms=([0-9.]+)",raw)
        assert len(samples)==6 and f"exact width={w} logits=5959680" in raw
        cost[w]=statistics.median(map(float,samples))
    return cost


def plan(data,compute,charge):
    all_widths=Counter()
    costs=[]
    for sample in data:
        cost=0
        pos=0
        while pos<len(sample):
            matches,p=sample[pos]
            chance=output=1
            utility=[(1-charge[1],-1)]
            for i,confidence in enumerate(p):
                chance*=confidence**1.5
                output+=chance
                if i+2 in charge:
                    utility.append((output-charge[i+2],-i-2))
            width=-max(utility)[1]
            pos+=min(matches+1,width)
            cost+=compute[width]+2.5
            all_widths[width]+=1
        costs.append(cost)
    return costs,all_widths


if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    data=read(65536)
    previous=prices("v19-mid")
    new=prices("v20-mid")
    old=dict(zip(new,[9.9,12.,14.1,15.8,19.8,23.6]))
    print("medians for complete verification rounds (ms)")
    for w in new:
        print(w,round(previous[w],4),round(new[w],4),round(100*(new[w]/previous[w]-1),2))
    baseline,hist=plan(data,new,{w:old[w]*.225 for w in old})
    print("archived offline confidence with unchanged schedule",hist,sum(hist.values()))
    for rate in (150,175,200,225,250,275,300):
        scores,counts=plan(data,new,{w:new[w]*rate/1000 for w in new})
        print("rate",rate,"estimated time change %",round(100*(sum(scores)/sum(baseline)-1),2),
              "individual changes",*[round(100*(a/b-1),1) for a,b in zip(scores,baseline)],
              "rounds",sum(counts.values()))
