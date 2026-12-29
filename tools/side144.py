"""Replay draft siblings at arbitrary depths with no extra verification rows."""
from collections import Counter
from math import sqrt
from pathlib import Path
import sys

from lookup65 import AUDIT
from opening58 import B, WIDTHS, read
from replay62 import choices, tail_inputs
from sibling71 import costs
from tiles94 import save

POLICIES = ("control","first_only","probability","preview","discount","force")
VERSIONS = (142,143)


def choose(policy,width,pairs,draws,weight):
    """Return a zero-based sibling depth, or -1 to retain the linear window."""
    if width<3 or policy=="control":
        return -1
    # w rows hold the anchor and w-1 proposals. An alternate at depth d
    # needs its leader at d too, so d cannot exceed w-3.
    reach = 1.
    scores = []
    for d in range(width-1):
        _,p,_,q = pairs[d]
        u = draws[d]
        if policy=="probability":
            lead,second = p,q
        else:
            lead = ((1-weight)*p+weight*(u<p))*sqrt(p)
            second = ((1-weight)*q+weight*(p<=u<p+q))*sqrt(q)
        if d<width-2 and (not d or policy!="first_only"):
            discount = .9**d if policy=="discount" else 1.
            scores.append(reach*second*discount)
        reach *= lead
    best = max(scores)
    return scores.index(best) if best>reach or policy=="force" else -1


def score(width,depth,matches,pairs,target):
    # Observe target IDs only after the decision. A leaf hit commits the
    # alternate and supplies a correction. There are no children below it.
    if depth<0:
        return min(width,1+matches),False,False
    assert 0<=depth<=width-3
    hit = matches==depth and pairs[depth,2]==target[depth]
    lost = matches>=width-1
    return min(width-1,1+matches)+int(hit),hit,lost


def screen(case):
    import numpy as np
    base = AUDIT if case=="agent" else Path("results/v62-audit-fixed")
    assert all((base/name).is_file() for name in ("pred.csv","first.csv","reuse.csv"))
    pack = choices(case,base=base)
    frames,audit,table,cap,head,raw,hit,nxt = pack
    starts,normal,active,planned,_ = tail_inputs(case,pack,base)
    rows = np.loadtxt(f"results/v144-{case}.csv",delimiter=",")
    assert rows.shape==(len(head),30) and np.array_equal(rows[:,:2],head[:,:2])
    ranks = rows[:,2:].reshape(len(head),7,4)
    assert np.array_equal(ranks[:,:,:2].reshape(len(head),14),raw[:,0,3:])
    assert np.array_equal(ranks[:,0,2],head[:,11])
    assert np.allclose(ranks[:,0,3],ranks[:,0,1]*np.exp((head[:,12]-head[:,10]).astype(np.float32).astype(float)),
                       atol=1e-14,rtol=1e-14)
    assert np.all(ranks[:,:,0]!=ranks[:,:,2]) and np.all(np.isin(ranks[:,:,2],table))
    assert np.all(ranks[:,:,1]>=ranks[:,:,3]) and np.all(ranks[:,:,3]>=0)
    assert np.all(ranks[:,:,1]+ranks[:,:,3]<=1.000001)
    for turn,first in enumerate(starts):
        size = int(sum(frames["turn"]==turn))
        end = size-int(size==cap)
        for policy in POLICIES:
            pos = rounds = skips = forks = recovered = lost = 0
            visits, depths, wins = Counter(), Counter(), Counter()
            last = -8
            while pos<end:
                i = int(first+pos)
                low = rounds>=16 and pos*2<rounds*5
                gap = i-last
                room = pos+8<=cap
                bypass = low and room and 1<=gap<7 and planned[last,gap]==1 and (
                    0<=audit[i,2]<.75 and head[i,2]>.5)
                skips += int(bypass)
                width = 1
                if room and not bypass:
                    width = int(active[i] if low else normal[i])
                    last = i
                depth = choose(policy,width,ranks[i],head[i,2:9],.5 if low else 0.)
                n,win,drop = score(width,depth,int(hit[i,0]),ranks[i],nxt[i])
                assert 1<=n<=width and not (win and drop)
                if depth>=0:
                    forks += 1
                    recovered += int(win)
                    lost += int(drop)
                    depths[depth] += 1
                    wins[depth] += int(win)
                if policy=="control" and case=="agent":
                    assert (int(audit[i,12]),int(audit[i,13]))==(-2 if bypass else width,n)
                visits[width] += 1
                pos += n
                rounds += 1
            assert pos==end
            yield dict(case=case,turn=turn,policy=policy,rounds=rounds,accepted=pos-rounds,
                       skips=skips,forks=forks,recovered=recovered,lost=lost,expanded=0,
                       **{f"w{w}":visits[w] for w in WIDTHS},**{f"base{w}":visits[w] for w in WIDTHS},
                       **{f"d{d}":depths[d] for d in range(6)},**{f"win{d}":wins[d] for d in range(6)})


def price(data):
    # Both matched series use the same executable and v131 settings on
    # their control side. Use only controls for the per-turn width prices.
    return [p for v in VERSIONS for p in costs(data,v,flag="signed_prompt",enabled_value=0)]


def check():
    data = read(B/"v144-sibling.csv")
    assert [(r["case"],int(r["turn"]),r["policy"]) for r in data]==[
        (case,turn,policy) for case,n in (("agent",4),("fixed",6)) for turn in range(n) for policy in POLICIES]
    for r in data:
        assert sum(int(r[f"w{w}"]) for w in WIDTHS)==int(r["rounds"])
        assert all(r[f"w{w}"]==r[f"base{w}"] for w in WIDTHS)
        assert sum(int(r[f"d{d}"]) for d in range(6))==int(r["forks"])
        assert sum(int(r[f"win{d}"]) for d in range(6))==int(r["recovered"])
        assert int(r["lost"])+int(r["recovered"])<=int(r["forks"])<=int(r["rounds"])
        assert int(r["expanded"])==0
        assert all(0<=int(r[f"win{d}"])<=int(r[f"d{d}"]) for d in range(6))
        if r["policy"]=="first_only":
            assert r["d0"]==r["forks"]
        if r["policy"]=="control":
            assert int(r["forks"])==0
    prices = price(data)
    assert [{k:str(v) for k,v in r.items()} for r in prices]==read(B/"v144-sibling-cost.csv")
    print("case policy rounds forks recovered lost deep_forks deep_hits ms_saved_by_control")
    for case in ("agent","fixed"):
        for policy in POLICIES:
            rows = [r for r in data if (r["case"],r["policy"])==(case,policy)]
            turns = [r for r in prices if (r["case"],r["policy"])==(case,policy)]
            labels = list(dict.fromkeys(r["label"] for r in turns))
            assert len(labels)==4
            totals = {k:sum(int(r[k]) for r in rows) for k in ("rounds","forks","recovered","lost","d0","win0")}
            print(case,policy,*(totals[k] for k in ("rounds","forks","recovered","lost")),
                  totals["forks"]-totals["d0"],totals["recovered"]-totals["win0"],
                  *(round(sum(r["base_ms"]-r["nominal_ms"] for r in turns if r["label"]==label),3)
                    for label in labels))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Optional export requires both private proposal archives.")
    if sys.argv[1:]:
        rows = [r for case in ("agent","fixed") for r in screen(case)]
        prices = price(rows)
        save(144,"sibling",rows)
        save(144,"sibling-cost",prices)
    check()
