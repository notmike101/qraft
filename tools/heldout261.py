"""On independent prompts replay both the original and new eviction orders."""
import json
import sys

from pages260 import ROOT, fields, load, records, replay, save


def check(case):
    assert case in ("mail","batch")
    order,streams,sizes,actual,digest=load(case,192000,protected=True)
    ref=f"long259-{case}-a"
    counts=fields(records(ref),"kv_misses=")
    agent=json.loads((ROOT/digest["name"]/"agent.json").read_text())
    rows=[]
    for l,(rank,stream,slots) in enumerate(zip(order,streams,sizes,strict=True)):
        before=replay(rank,stream,slots,0)
        after=replay(rank,stream,slots,"bound64")
        for t,(a,b) in enumerate(zip(before,after,strict=True)):
            assert b["misses"]==actual[t,l]
            rows.append(dict(case=case,turn=t,layer=l+2,before=a["misses"],after=b["misses"],
                             fallback=b["fallback_batches"]))
    for t,k in enumerate(counts):
        assert int(k["kv_misses"])==sum(r["before"] for r in rows if r["turn"]==t)
    digest.update(before=sum(r["before"] for r in rows),after=sum(r["after"] for r in rows),
                  visible=sum(t["visible"] for t in agent["turns"]),checks=sum(t["passed"] for t in agent["turns"]))
    print(case,digest["visible"],"IDs matched",digest["checks"],"/4",digest["before"],"->",digest["after"])
    return digest,rows


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    if sys.argv[1:]:
        check(sys.argv[1])
    else:
        audit,rows=zip(*(check(k) for k in ("mail","batch")))
        save("benchmarks/v261-independent.csv",audit)
        save("benchmarks/v261-independent-pages.csv",[r for group in rows for r in group])
