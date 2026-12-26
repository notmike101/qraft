"""Decompose measured work for fixed and interactive sessions. Phase times include EOS."""
from collections import Counter
from pathlib import Path
import sys


def records(labels):
    out=[]
    for label in labels:
        log=(Path("results")/label/"log.txt").read_text().splitlines()
        def values(key):
            return [dict(word.split("=") for word in line.split() if "=" in word)
                    for line in log if line.startswith(key)]
        costs=values("width_cost ")
        for i,(turn,bank,kv) in enumerate(zip(values("run="),values("bank_steps="),values("kv_misses="),strict=True)):
            rows=[r for r in costs if int(r["run"])==i]
            assert i==int(turn["run"])
            assert sum(int(r["rounds"]) for r in rows)==int(turn["rounds"])
            assert sum(int(r["accepted"]) for r in rows)==int(turn["accepted"])
            n=int(turn["visible"])-1
            out.append((n,1000*n/float(turn["gen_tps"]),rows,int(bank["link_bytes"]),int(kv["kv_link_bytes"])))
    return out


def summary(labels):
    counts,elapsed,verify=Counter(),Counter(),Counter()
    intervals=ms=experts=kv=0
    for n,t,rows,b,k in records(labels):
        intervals+=n
        ms+=t
        experts+=b
        kv+=k
        for r in rows:
            w=int(r["width"])
            counts[w]+=int(r["rounds"])
            elapsed[w]+=float(r["total_ms"])
            verify[w]+=float(r["verify_ms"])
    rounds=sum(counts.values())
    print(*labels)
    print(f"{intervals} visible intervals / {rounds} rounds = {intervals/rounds:.4f}, "
          f"{1000*intervals/ms:.3f} tok/s, {ms/rounds:.3f} visible ms/round")
    print(f"Demand including tool evaluation {experts/1e9:.4f} GB experts, {kv/1e9:.4f} GB KV")
    print(f"Scalar rounds {counts[1]/rounds:.2%}, fraction of total phase time {elapsed[1]/sum(elapsed.values()):.2%}")
    print("width rounds phase_ms/round verify_ms/round")
    for w in sorted(counts):
        if counts[w]:
            print(w,counts[w],round(elapsed[w]/counts[w],3),round(verify[w]/counts[w],3))
    return intervals,counts,elapsed


if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    _,base,prices=summary(["v4-v20-live-joint-"+x for x in "ab"])
    for label in sys.argv[1:]:
        n,counts,elapsed=summary([label])
        cost=sum(prices[w]/base[w]*count for w,count in counts.items())
        print(f"Agent mix at fixed per-width costs {1000*n/cost:.3f} tok/s, "
              f"actual phase ratio {1000*n/sum(elapsed.values()):.3f} tok/s")
    print("Phase ratios include terminal EOS work. Reweighting is descriptive only.")
