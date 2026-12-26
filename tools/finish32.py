"""Compare per-layer medians with matched route and batch mixtures."""
from gates19 import read
from six30 import fixed,agent
from statistics import mean

if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    traces=[]
    for run in "ab":
        data,layers=read(f"results/v32-finish-{run}.log")
        assert layers=={13:16,14:24}
        for offset in (24,96):
            traces.append((data,offset))
    for q in (13,14):
        for name,widths in (("fixed",fixed),("agent",agent)):
            def cost(d,o,arm):
                return sum(d[o,b,q,arm]*n for b,n in widths.items() if b>1)
            def evaluate(arm):
                change=[100*(cost(d,o,arm)/cost(d,o,0)-1) for d,o in traces]
                return round(mean(change),3),arm,[round(c,3) for c in change]
            print(q,name,"mean time change %, variant, four comparisons")
            for row in sorted(evaluate(a) for a in range(14)): print(*row)

