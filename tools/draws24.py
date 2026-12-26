"""Counterfactual schedule costs using causal decisions. Never feed traces to generation."""
from pathlib import Path
from collections import Counter
import csv
import sys
from compare16 import process,signatures
from compare19 import check

WIDTHS=(1,2,3,4,6,8)


def read(agent):
    name="agent24-audit" if agent else "v24-audit"
    ref="agent23-inter" if agent else "v23-inter"
    folder,meta=process(name)
    path=Path("results")/(name+"-draws.csv")
    check([ref,name],agent,"--audit-draws","audit",(str(path),))
    samples=[[] for _ in range(4 if agent else 6)]
    with path.open() as f:
        for r,i,mass,hit,w,*cols in csv.reader(f):
            arr=samples[int(r)]
            assert int(i)==len(arr)
            assert len(cols) in (7,10)
            p=list(map(float,cols[:7]))
            assert len(p)==7 and all(0<=x<=1 for x in p)
            assert int(w) in WIDTHS and 0<=int(hit)<=7
            arr.append((float(mass),int(hit),int(w),p))
    costs=Counter()
    counts=Counter()
    for label in (["agent23-inter"] if agent else ["v4-v23-live-inter-a","v4-v23-live-inter-b"]):
        for line in signatures(process(label)[0],"width_cost "):
            t=dict(k.split("=") for k in line.split()[1:])
            costs[int(t["width"])]+=float(t["total_ms"])
            counts[int(t["width"])]+=int(t["rounds"])
    times={w:costs[w]/counts[w] for w in WIDTHS}
    runs=[dict(k.split("=") for k in line.split()) for line in signatures(folder,"run=")]
    actual=[list(map(int,line.split()[1:])) for line in signatures(folder,"widths_123468 ")]
    for sample,r,expected in zip(samples,runs,actual,strict=True):
        assert len(sample)==int(r["visible"])
        assert all(i+v[1]<len(sample) for i,v in enumerate(sample))
        result=estimate(sample,times,reserve=1536 if agent else 512)
        assert [result["counts"][w] for w in WIDTHS]==expected,(r["seed"],result,expected)
        assert result["accepted"]==int(r["accepted"])
        assert result["rollbacks"]==int(r["rollbacks"])
        assert result["rounds"]==int(r["rounds"])
    print("Replayed width counts, accepted totals and rollbacks",sum(map(len,samples)),sum(map(sum,actual)))
    print("ms prices",times)
    return samples,times


def estimate(sample,cost,mass_cut=0,prev_cut=0,span=0,mode="lead",bypass_ms=2.,rate=0,reserve=512,guard=False,trace=None):
    steps=0
    counts=Counter()
    skipped=rollbacks=accepted=avoidable=0
    elapsed=0
    budget=observed=delivered=0
    # With a capped answer the last emitted token doesn't trigger a new round.
    pos=0
    end=len(sample)-int(len(sample)==reserve)
    while pos<end:
        mass,hit,b,p=sample[pos]
        eligible=pos+8<=reserve
        bypass=False
        if (eligible and budget and 0<=mass<mass_cut and
                (not guard or (observed>=16 and delivered*5<observed*12))):
            bypass=True
            skipped+=1
            avoidable+=int(b==1)
            budget-=1
            b=1
            elapsed-=bypass_ms
        else:
            if rate:
                surv=expected=1.
                best=expected-cost[1]*rate/1000
                b=1
                if pos+8<=reserve:
                    for n,c in enumerate(p,2):
                        surv*=c**1.5
                        expected+=surv
                        if n in cost and expected-cost[n]*rate/1000>best:
                            b=n
                            best=expected-cost[n]*rate/1000
            keep=min(b,hit+1)
            if eligible:
                observed+=1
                delivered+=keep
            if mode=="lead":
                weak=p[0]<prev_cut
            elif mode=="after":
                weak=keep<7 and p[keep]<prev_cut
            elif mode=="single":
                weak=b==1
            elif mode=="miss":
                weak=keep<b
            elif mode=="any":
                weak=True
            else:
                raise ValueError(mode)
            budget=span if weak else 0
        elapsed+=cost[b]
        keep=min(b,hit+1)
        if trace is not None:
            trace[pos]=(-1 if bypass else b,keep)
        pos+=keep
        counts[b]+=1
        accepted+=keep-1
        rollbacks+=keep<b
        steps+=1
    return dict(counts=counts,rounds=steps,accepted=accepted,rollbacks=rollbacks,total=elapsed,
                skipped=skipped,avoidable=avoidable)


def compare(agent):
    samples,cost=read(agent)
    reserve=1536 if agent else 512
    base=[estimate(s,cost,reserve=reserve)["total"] for s in samples]
    def evaluate(*args,**kw):
        estimates=[estimate(s,cost,*args,reserve=reserve,**kw) for s in samples]
        per=[r["total"]/b for r,b in zip(estimates,base)]
        savings=100*(1-sum(r["total"] for r in estimates)/sum(base))
        return (round(savings,3),sum(e["skipped"] for e in estimates),
                sum(e["avoidable"] for e in estimates),*[round(100*(1-v),2) for v in per])
    print("ms saved % (+ is faster), skipped, previously scalar, individual %")
    for mode in ("single","miss","lead","after","any"):
        variants=[]
        for cut in ([.25,.5,.75] if mode in ("lead","after") else [1.]):
            for m in [.1,.25,.5,.75,.9,1.01]:
                for n in (1,2,4):
                    result=evaluate(m,cut,n,mode)
                    variants.append((result,(m,cut,n)))
        print(mode,"best historical estimate, parameters",max(variants))
    for m in (.25,.5,.75,1.01):
        print("single, one step",m,evaluate(m,1.,1,"single"))
    for price in (1.5,1.8,2.0):
        print("guarded, savings per skip",price,evaluate(.75,.75,4,"after",guard=True,bypass_ms=price))
    for rate in (125,150,175,200,225,250,275):
        print("new prices",rate,evaluate(rate=rate))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    for name in sys.argv[1:]:
        compare(name=="agent")
