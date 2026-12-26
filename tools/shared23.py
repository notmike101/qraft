"""Require two-offset improvement on captured routes. No online schedule or output changes."""
import sys
from gates19 import read

WEIGHTS={2:69,3:57,4:87,6:80,8:146}

def table(mode):
    times,layers=read(f"results/v23-{mode}.log")
    print(mode,layers,"change % by offset and weighted us per layer")
    def average(qs,a,o,widths):
        return sum(times[o,b,q,a]*layers[q]*WEIGHTS[b] for q in qs for b in widths)/(
            sum(layers[q] for q in qs)*sum(WEIGHTS[b] for b in widths))
    for qs in ([q] for q in layers):
        for widths in [list(WEIGHTS),[2,3],[4,6,8]]:
            samples=[[average(qs,a,o,widths) for o in (24,96)] for a in range(14)]
            def deltas(a):
                return [100*(x/y-1) for x,y in zip(samples[a],samples[0])]
            rank=sorted(range(14),key=lambda a:max(deltas(a)))
            print(qs,widths,[(a,*[round(d,2) for d in deltas(a)]) for a in rank[:4]])
    for a in range(14):
        values=[average(layers,a,o,WEIGHTS) for o in (24,96)]
        if a==0: base=values
        print(a,*[round(100*(v/r-1),2) for v,r in zip(values,base)],*[round(v,3) for v in values])

if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    for mode in sys.argv[1:] or ("gate","down"):
        table(mode)
