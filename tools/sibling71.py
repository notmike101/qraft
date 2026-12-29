"""Causal screening of one sibling at the first draft position.

A sibling is a second child of the current anchor, not a continuation of
the first child. This models verifier capacity, never running a real tree
or feeding future target tokens into policy decisions.
"""
from collections import Counter
from math import exp, prod, sqrt
from pathlib import Path
import sys

from fusion71 import save
from lookup65 import AUDIT
from opening58 import B, WIDTHS, read
from replay62 import COST, choices, tail_inputs

POLICIES = ("control","expand_pair","draw_pair","replace_last","price_both")


def choose(policy,width,confidence,leader,runner_up,draws):
    """Return total verifier rows and whether its last row is a sibling."""
    if policy=="control" or width<2:
        return width,False
    p = float(confidence[0])
    second = p*exp(float(runner_up)-float(leader))
    assert 0<=second<=p and p+second<=1.000001
    draw = p<=draws[0]<p+second
    if policy in ("expand_pair","draw_pair"):
        use = width==2 and (policy=="expand_pair" or draw)
        return width+int(use),bool(use)
    if policy=="replace_last" and width==2:
        return width,False
    # Use the same confidence and preview weighting as v69, extended to
    # the second probability interval. Only this node can be recovered.
    gain = .5*(second+float(draw))*sqrt(second)
    choices = [(0.,width,False)]
    if width>=3:
        final = prod(.5*(float(p)+float(u<p))*sqrt(float(p))
                     for p,u in zip(confidence[:width-1],draws[:width-1],strict=True))
        choices.append((gain-final,width,True))
    if policy=="price_both" and width+1 in WIDTHS:
        choices.append((gain-.25*(COST[width+1]-COST[width]),width+1,True))
    _,rows,fork = max(choices,key=lambda item:item[0])
    return rows,fork


def screen(case):
    base = AUDIT if case=="agent" else Path("results/v62-audit-fixed")
    assert all((base/name).is_file() for name in ("pred.csv","first.csv","reuse.csv"))
    pack = choices(case,base=base)
    frames,audit,_,cap,head,raw,hit,nxt = pack
    starts,normal,active,planned,_ = tail_inputs(case,pack,base)
    for turn,first in enumerate(starts):
        size = sum(frames["turn"]==turn)
        end = size-int(size==cap)
        for policy in POLICIES:
            pos = rounds = skips = forks = recovered = expanded = 0
            visits = Counter()
            original = Counter()
            last = -8
            while pos<end:
                i = int(first+pos)
                low = rounds>=16 and pos*2<rounds*5
                room = pos+8<=cap
                gap = i-last
                bypass = low and room and 1<=gap<7 and planned[last,gap]==1 and (
                    0<=audit[i,2]<.75 and head[i,2]>.5)
                if bypass:
                    skips += 1
                width,branch = 1,False
                if room and not bypass:
                    width = int(active[i] if low else normal[i])
                    last = i
                rows = width
                if low and width>=2:
                    assert head[i,9]==raw[i,0,3] and head[i,9]!=head[i,11]
                    rows,branch = choose(policy,width,raw[i,0,4::2],head[i,10],head[i,12],head[i,2:9])
                # Only now score the proposed tree. The correction after a
                # sibling match is sampled by the target at its child node.
                assert rows in WIDTHS and (not branch or rows>=3)
                n = min(rows-int(branch),1+int(hit[i,0]))
                if branch:
                    forks += 1
                    expanded += int(rows>width)
                    if n==1 and head[i,11]==nxt[i,0]:
                        n = 2
                        recovered += 1
                if policy=="control" and case=="agent":
                    assert (int(audit[i,12]),int(audit[i,13]))==(-2 if bypass else rows,n)
                original[width] += 1
                visits[rows] += 1
                pos += n
                rounds += 1
            assert pos==end
            yield dict(case=case,turn=turn,policy=policy,rounds=rounds,accepted=pos-rounds,skips=skips,
                       forks=forks,recovered=recovered,expanded=expanded,
                       **{f"w{w}":visits[w] for w in WIDTHS},**{f"base{w}":original[w] for w in WIDTHS})


def costs(rows,version,*,flag=None,enabled_value=1):
    timings = read(B/f"v{version}-rounds.csv")
    trials = read(B/f"v{version}-trials.csv")
    switch = flag or ("four_chunks" if version==69 else "fused_panel")
    for r in rows:
        case,turn = r["case"],int(r["turn"])
        enabled = [t for t in trials if t["case"]==case and int(t[switch])==enabled_value]
        labels = list(dict.fromkeys(t["label"] for t in enabled))
        assert len(labels)==2
        for label in labels:
            reply = [t for t in enabled if t["label"]==label][turn]
            group = [t for t in timings if t["label"]==label and int(t["run"])==turn]
            assert int(r["rounds"])+int(r["accepted"])==int(reply["visible"])+int(reply["eos"])-1
            assert int(r["recovered"])<=int(r["forks"]) and int(r["expanded"])<=int(r["forks"])
            if r["policy"]=="control":
                assert all(int(r[k])==int(reply[k]) for k in ("skips","rounds","accepted"))
                assert {w:int(r[f"w{w}"]) for w in WIDTHS}=={int(a["width"]):int(a["rounds"]) for a in group}
            def price(prefix,credit):
                by_width = {int(a["width"]):(float(a["total_ms"])+(
                    credit*int(reply["skips"]) if int(a["width"])==1 else 0))/int(a["rounds"])
                    for a in group if int(a["rounds"])}
                return sum(int(r[f"{prefix}{w}"])*by_width[w] for w in WIDTHS if int(r[f"{prefix}{w}"]))-credit*int(r["skips"])
            base = sum(float(a["total_ms"]) for a in group)
            nominal = price("w",1.25)
            if r["policy"]=="control":
                assert abs(nominal-base)<.001
            yield dict(version=version,label=label,case=case,turn=turn,policy=r["policy"],base_ms=round(base,5),
                       free_row_ms=round(price("base",1.25),5),nominal_ms=round(nominal,5),
                       zero_skip_ms=round(price("w",0.),5),full_skip_ms=round(price("w",1.5),5))


def check(versions):
    data = read(B/"v71-sibling.csv")
    assert [(r["case"],int(r["turn"]),r["policy"]) for r in data]==[
        (case,turn,policy) for case,n in (("agent",4),("fixed",6)) for turn in range(n) for policy in POLICIES]
    for r in data:
        assert all(sum(int(r[f"{k}{w}"]) for w in WIDTHS)==int(r["rounds"]) for k in ("w","base"))
        assert sum(w*(int(r[f"w{w}"])-int(r[f"base{w}"])) for w in WIDTHS)==int(r["expanded"])
    prices = [p for v in versions for p in costs(data,v)]
    assert [{k:str(v) for k,v in r.items()} for r in prices]==read(B/"v71-sibling-cost.csv")
    for case in ("agent","fixed"):
        for policy in POLICIES:
            rows = [r for r in data if (r["case"],r["policy"])==(case,policy)]
            totals = [sum(int(r[k]) for r in rows) for k in ("rounds","forks","expanded","recovered")]
            for v in versions:
                group = [r for r in prices if (r["version"],r["case"],r["policy"])==(v,case,policy)]
                print(v,case,policy,*totals,"ms saved",*[round(sum(r["base_ms"]-r[k] for r in group)/2,2)
                      for k in ("free_row_ms","nominal_ms","zero_skip_ms","full_skip_ms")])


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    versions = (69,71)
    if sys.argv[1:]==["export"]:
        rows = [r for case in ("agent","fixed") for r in screen(case)]
        save("sibling",rows)
        save("sibling-cost",[p for v in versions for p in costs(rows,v)])
    else:
        assert len(sys.argv)==1
    check(versions)
