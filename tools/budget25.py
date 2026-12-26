"""Use observed v25 costs for a schedule sensitivity test. Never used in generation."""
from collections import Counter
from pathlib import Path
import csv
from compare16 import signatures,process
from compare25 import live
from draws24 import read, estimate, WIDTHS


def main():
    samples,_=read(False)
    n=Counter()
    cost=Counter()
    verify=Counter()
    for label in live:
        root,_=process(label)
        for line in signatures(root,"width_cost "):
            row=dict(term.split("=") for term in line.split()[1:])
            w=int(row["width"])
            n[w]+=int(row["rounds"])
            cost[w]+=float(row["total_ms"])
            verify[w]+=float(row["verify_ms"])
        assert signatures(root,"generated_ids ")==signatures(Path("results/v24-audit"),"generated_ids ")
    assert sum(n.values())==1092 and set(n)==set(WIDTHS)
    costs={w:cost[w]/n[w] for w in WIDTHS}
    for w in WIDTHS:
        print("width",w,"N",n[w],"mean ms",round(costs[w],4),"verify",round(verify[w]/n[w],4),
              "required visible at 305.351",round(costs[w]*.305351,3))
    rows=[estimate(s,costs) for s in samples]
    assert sum((x["counts"] for x in rows),Counter())==Counter({w:n[w]//2 for w in WIDTHS})
    print("Price model includes EOS. Timed visible intervals exclude terminal work.")
    for name,discount in [("normal",0.),("skip scalar draft",2.)]:
        total=0
        for seed,s in enumerate(samples,16):
            assert len(s)<512
            best=[0.]*(len(s)+1)
            for i in reversed(range(len(s))):
                best[i]=min(costs[w]-(discount if w==1 else 0)+best[i+min(w,1+s[i][1])]
                            for w in WIDTHS if w==1 or i+8<=512)
            total+=best[0]
            print("hindsight",name,"seed",seed,"modeled tok/s",round((len(s)-1)*1000/best[0],2))
        print("hindsight",name,"pooled",round(sum(len(s)-1 for s in samples)*1000/total,3))
    # Observed throughput needed per-round improvements if we keep current work.
    for label in live:
        with (Path("results")/label/"timings.csv").open() as f:
            for row in csv.DictReader(f):
                nround=int(row["rounds"])
                intervals=int(row["visible"])-1
                elapsed=float(row["visible_ms"])
                saving=elapsed-intervals/0.300
                print(label,row["seed"],"required savings ms/round",round(saving/nround,3),
                      "percent",round(100*saving/elapsed,2))


if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    main()
