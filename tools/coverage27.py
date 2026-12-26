"""Compare causal suffix copying with captured draft predictions on the same anchors.
Only for measuring opportunity. This program is never imported by the engine.
"""
from collections import defaultdict, Counter
from pathlib import Path
from compare16 import process,signatures
from compare27 import live
from draws24 import read, WIDTHS


class Recent:
    def __init__(self,prompt):
        self.history=[]
        self.starts=defaultdict(list)
        for token in prompt:
            self.append(token)

    def append(self,token):
        h=self.history
        h.append(token)
        if len(h)>=3:
            self.starts[tuple(h[-3:])].append(len(h)-1)

    def lookup(self):
        h=self.history
        if len(h)<3: return 0,[]
        longest,chosen=0,[]
        for last in reversed(self.starts[tuple(h[-3:])][:-1]):
            length=3
            while length<=last and length<64 and h[last-length]==h[-1-length]:
                length+=1
            if length>longest:
                longest=length
                chosen=h[last+1:last+8]
                if length==64: break
        return longest,chosen


def hits(prompt,ids):
    context=Recent(prompt)
    out=[]
    for i,t in enumerate(ids):
        context.append(t)
        length,chosen=context.lookup()
        match=0
        for p,y in zip(chosen,ids[i+1:i+8]):
            if p!=y:break
            match+=1
        out.append((length,len(chosen),match))
    return out


def evaluate(sample,copies,ms,threshold=None,optimistic=False,skip=False):
    # Costs include terminal EOS work. Discounting 2 ms for a skipped
    # draft omits lookup and deferred feature publication costs.
    n=len(sample)
    assert n<512 and len(copies)==n
    if optimistic:
        best=[0.]*(n+1)
        for i in reversed(range(n)):
            _,hit,_,_=sample[i]
            _,size,matched=copies[i]
            opts=[ms[w]+best[i+min(w,1+hit)] for w in WIDTHS]
            if skip:
                opts.append(ms[1]-2+best[i+1])
            if threshold is not None and copies[i][0]>=threshold:
                opts += [ms[w]-2+best[i+min(w,1+matched)] for w in WIDTHS if 1<w<=size+1]
            best[i]=min(opts)
        return best[0],0,0
    total=0.
    i=used=accepted=0
    while i<n:
        _,hit,w,_=sample[i]
        length,size,matched=copies[i]
        if threshold is not None and length>=threshold and size:
            w=max(w for w in WIDTHS if w<=size+1)
            hit=matched
            total-=2.
            used+=1
            accepted+=min(w-1,hit)
        total+=ms[w]
        i+=min(w,1+hit)
    return total,used,accepted


def main():
    samples,_=read(False)
    counts=Counter()
    costs=Counter()
    trace=Path("results/v24-audit")
    for label in live:
        folder,_=process(label)
        assert signatures(folder,"generated_ids ")==signatures(trace,"generated_ids ")
        for line in signatures(folder,"width_cost "):
            row=dict(k.split("=") for k in line.split()[1:])
            counts[int(row["width"])]+=int(row["rounds"])
            costs[int(row["width"])]+=float(row["total_ms"])
    ms={w:costs[w]/counts[w] for w in WIDTHS}
    assert sum(counts.values())==1092
    print("v27 mean ms per width",ms)
    seqs=[list(map(int,x.split()[1:])) for x in signatures(folder,"generated_ids ")]
    prompt=list(map(int,signatures(folder,"prompt_ids ")[0].split()[1:]))
    assert len(prompt)==150000 and len(seqs)==len(samples)==6
    copies=[]
    for seed,(ids,sample) in enumerate(zip(seqs,samples),16):
        assert len(ids)==len(sample)
        c=hits(prompt,ids)
        copies.append(c)
        print("seed",seed,"positions",len(c),"copy beats DFlash at",
              sum(t[2]>s[1] for t,s in zip(c,sample)),"anchors, 4+ gain",
              sum(t[2]-s[1]>=4 for t,s in zip(c,sample)))
    visible=sum(len(s)-1 for s in samples)
    assert visible==2125
    for optimistic,skip in ((False,False),(True,False),(True,True)):
        for threshold in ([None,3] if optimistic else [None,3,4,5,6,8,12,16]):
            results=[evaluate(s,c,ms,threshold,optimistic,skip) for s,c in zip(samples,copies)]
            total,uses,accepted=map(sum,zip(*results))
            print("hindsight+scalar-skip" if skip else "hindsight" if optimistic else "causal","suffix",threshold,"modeled pooled",
                  round(1000*visible/total,2),"per seed",
                  [round(1000*(len(s)-1)/v[0],2) for s,v in zip(samples,results)],
                  "" if optimistic else f"uses {uses} accepted {accepted}")


if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    main()
