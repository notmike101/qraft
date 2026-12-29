"""Causal offline screening of confidence calibration and width pricing.

Only aggregate counters leave the workstation. Priors and width choices use
information available through the current anchor. Measured costs per turn
are applied to the resulting histograms in a separate pass.
"""
from collections import Counter
from pathlib import Path
import sys

from lookup65 import AUDIT
from opening58 import B, WIDTHS, read, signatures
from replay62 import COST, choices, tail_inputs
from session69 import save


VARIANTS = ("control","observed_yield","reliability","agreement","both","agreement_yield")


def choose(index,proposal,confidence,draws,old,history,rate):
    # The inputs are the current proposal scores and token IDs, RNG preview,
    # an earlier proposal aligned to the same positions, and committed
    # history. No future outcomes or benchmark prices enter this function.
    keys = []
    best,width = 0.,1
    survival,extra = 1.,0.
    for slot in range(7):
        p = float(confidence[slot])
        lead = int(draws[slot] < p)
        chance = .5*(p+lead)*p**.5
        agree = int(proposal[slot]==old[slot]) if slot<len(old) else -1
        key = (slot>0, min(int(4*p),3), lead, agree if index=="agreement" else -1)
        keys.append(key)
        if index:
            wins,seen = history[key]
            # A fixed prior of sixteen trials at the existing prediction.
            chance = (16*chance+wins)/(16+seen)
        survival *= chance
        extra += survival
        w = slot+2
        utility = extra-rate*(COST[w]-COST[1])
        if COST[w] and utility>best:
            best,width = utility,w
    return width,keys


def screen(case):
    from collections import defaultdict
    base = AUDIT if case=="agent" else Path("results/v62-audit-fixed")
    pack = choices(case,base=base)
    frames,audit,_,cap,head,raw,hit,_ = pack
    starts,normal,active,planned,_ = tail_inputs(case,pack,base)
    ref = Path("results") / ("agent68-cache-overlap68" if case=="agent" else "v68-overlap68")
    ids = [list(map(int,line.split()[1:])) for line in signatures(ref,"generated_ids ")]
    assert ids==[frames["token"][frames["turn"]==i].tolist() for i in range(len(starts))]
    for turn,first in enumerate(starts):
        size = len(ids[turn])
        end = size-int(size==cap)
        for variant in VARIANTS:
            adapt = variant in ("observed_yield","both","agreement_yield")
            index = ("agreement" if variant in ("agreement","agreement_yield") else
                     "reliability" if variant in ("reliability","both") else "")
            # Reset between replies. Never learn from a previous repetition.
            history = defaultdict(lambda:[0,0])
            visits = Counter()
            last,rounds,pos,accepted,skips,priced,updates = -8,0,0,0,0,0.,0
            while pos<end:
                i = int(first+pos)
                low = rounds>=16 and pos*2<rounds*5
                room = pos+8<=cap
                gap = i-last
                bypass = low and room and 1<=gap<7 and planned[last,gap]==1 and (
                    0<=audit[i,2]<.75 and head[i,2]>.5)
                keys = []
                if bypass:
                    skips += 1
                    width = 1
                elif not room:
                    width = 1
                else:
                    if low:
                        # Nominal elapsed time uses only configured costs for
                        # rounds already executed. The outcome scoring pass
                        # uses the separate measured times including waits.
                        rate = pos/priced if adapt else .25
                        old = raw[last,0,3::2][gap:] if 1<=gap<7 else ()
                        width,keys = choose(index,raw[i,0,3::2],raw[i,0,4::2],head[i,2:9],old,history,rate)
                        if variant=="control":
                            assert width==active[i]
                    else:
                        width = int(normal[i])
                    last = i
                # Reveal at most the verified prefix and first rejection
                # AFTER choosing. Censored positions cannot update history.
                n = min(width,int(hit[i,0])+1) if width>1 else 1
                if variant=="control" and case=="agent":
                    assert (int(audit[i,12]),int(audit[i,13]))==(-2 if bypass else width,n)
                if index and keys:
                    for j in range(min(n,width-1)):
                        entry = history[keys[j]]
                        entry[0] += int(j<n-1)
                        entry[1] += 1
                        updates += 1
                visits[width] += 1
                rounds += 1
                priced += COST[width]-(1.25 if bypass else 0.)
                accepted += n-1
                pos += n
            assert pos==end
            yield dict(case=case,turn=turn,policy=variant,rounds=rounds,accepted=accepted,
                       skips=skips,updates=updates,**{f"w{w}":visits[w] for w in WIDTHS})


def cost(rows,version=68,flag="host_overlap"):
    tasks = read(B/f"v{version}-trials.csv")
    raw = read(B/f"v{version}-rounds.csv")
    for row in rows:
        case,turn = row["case"],int(row["turn"])
        labels = list(dict.fromkeys(item["label"] for item in tasks
                                    if item["case"]==case and (flag is None or int(item[flag]))))
        assert len(labels)==(4 if flag is None else 2)
        for label in labels:
            reply = [r for r in tasks if r["label"]==label][turn]
            data = [r for r in raw if r["label"]==label and int(r["run"])==turn]
            visits = {w:int(row[f"w{w}"]) for w in WIDTHS}
            assert sum(visits.values())==int(row["rounds"])
            assert int(row["rounds"])+int(row["accepted"])==int(reply["visible"])+int(reply["eos"])-1
            base = sum(float(r["total_ms"]) for r in data)
            if row["policy"]=="control":
                assert visits=={int(r["width"]):int(r["rounds"]) for r in data}
                assert all(int(row[k])==int(reply[k]) for k in ("skips","rounds","accepted"))
            def price(credit):
                # Put skipped drafts back into the recorded width-one cost
                # before deducting them from the counterfactual path.
                values = {int(r["width"]):(float(r["total_ms"])+(credit*int(reply["skips"]) if
                          int(r["width"])==1 else 0.))/int(r["rounds"]) for r in data if int(r["rounds"])}
                total = sum(values[w]*n for w,n in visits.items() if n)-credit*int(row["skips"])
                if row["policy"]=="control":
                    assert abs(total-base)<.001
                return round(total,5)
            yield dict(label=label,case=case,turn=turn,policy=row["policy"],base_ms=round(base,5),
                       nominal_ms=price(1.25),zero_ms=price(0.),full_ms=price(1.5))


def check():
    rows=read(B/"v69-calibration.csv")
    prices=read(B/"v69-prices.csv")
    assert len(rows)==10*len(VARIANTS)
    assert prices==[{k:str(v) for k,v in r.items()} for r in cost(rows)]
    for case,turns in (("agent",4),("fixed",6)):
        for policy in VARIANTS:
            group = [r for r in rows if r["case"]==case and r["policy"]==policy]
            assert [int(r["turn"]) for r in group]==list(range(turns))
            live = [r for r in prices if r["case"]==case and r["policy"]==policy]
            assert len(live)==2*turns
            delta = [round(sum(float(r["base_ms"])-float(r[key]) for r in live)/2,3)
                     for key in ("zero_ms","nominal_ms","full_ms")]
            print(case,policy,*(sum(int(r[k]) for r in group) for k in
                              ("rounds","accepted","skips","updates")),"estimated ms saved",*delta)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        rows = list(screen("agent"))+list(screen("fixed"))
        save("calibration",rows)
        save("prices",list(cost(rows)))
    else:
        assert len(sys.argv)==1
    check()
