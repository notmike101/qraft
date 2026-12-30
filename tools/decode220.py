"""Reconcile unprofiled draft, verification and streaming time. Compare independent orders."""
import sys
from statistics import mean

from request_pairs import starts,stream,follow
from trials219 import PAIRS as PRIOR
from trials220 import PAIRS

SAME = ("seed","visible","eos","cached","evaluated","output_ids_sha256","rounds","proposals",
        "accepted","rollbacks","fallbacks","skips","kv_bytes","expert_bytes")


def report(series,agent):
    arms = []
    for label,case,on,rows in starts(series):
        if case!=agent:
            continue
        cold = rows[0]
        def total(key):
            return sum(float(t[key]) for t in rows)
        spans = total("last_ms")-total("ttft_ms")
        intervals = sum(int(t["visible"])-1 for t in rows)
        assert abs(stream(rows)*spans/1000-intervals)<1e-6
        margins = [1000*(int(t["visible"])-1)/300-(float(t["last_ms"])-float(t["ttft_ms"])) for t in rows]
        if not agent:
            assert total("rounds")==507 and total("skips")==0 and intervals==2125
        else:
            assert total("rounds")==2429 and intervals==4511
        result = dict(prefill_ms=float(cold["prefill_ms"]),process_ms=float(cold["process_s"])*1000,
                      stream_ms=spans,draft_ms=total("draft_ms"),verify_ms=total("verify_ms"),
                      other_ms=sum(total(k) for k in ("sample_ms","publish_ms","rollback_ms")))
        arms.append((on,rows,result))
        print(label,"pooled",round(stream(rows),4),"follow" if agent else "floor margin ms",
              round(follow(rows[1:]) if agent else min(margins),4))
    deltas = []
    for i in (0,2):
        (off,base,c),(on,new,t) = sorted(arms[i:i+2],key=lambda r:r[0])
        assert on and not off
        for a,b in zip(base,new,strict=True):
            assert all(a[k]==b[k] for k in SAME),[k for k in SAME if a[k]!=b[k]]
        saved = {k:round(c[k]-t[k],5) for k in c}
        print("control minus candidate ms",saved)
        deltas.append(saved)
    return {k:mean(d[k] for d in deltas) for k in deltas[0]}


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=1:
        raise SystemExit("Enable assertions")
    for agent in (False,True):
        print("Review" if agent else "Fixed")
        old = report(PRIOR,agent)
        new = report(PAIRS,agent)
        print("Change in paired saving across studies, ms",
              {k:round(new[k]-old[k],4) for k in new})
