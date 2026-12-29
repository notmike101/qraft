"""Test reuse of an unused draft suffix only after observed prefix agreement.

This is offline replay. There is no path from this module to the live scheduler.
Prices are applied after all decisions. Never export token identities or proposals.
"""
from collections import Counter
from pathlib import Path
import sys

from calibration69 import cost
from lookup65 import AUDIT
from opening58 import B, WIDTHS, digest, read
from replay62 import choices, tail_inputs
from tiles94 import save

POLICIES = ("control","once","chain","pair")
FIXED = Path("results/v62-audit-fixed")


def reuse(policy,prior,committed,width,used):
    # Both arrays end at the current anchor. No outcome or future token is
    # available here. Avoid consuming more than the unused mask positions.
    assert 1<=len(prior)==len(committed)<7 and 1<=width<=8-len(prior)
    if policy=="control" or width==1 or (policy=="once" and used) or (policy=="pair" and width!=2):
        return False
    return all(x==y for x,y in zip(prior,committed,strict=True))


def screen(case):
    base = AUDIT if case=="agent" else FIXED
    if case=="agent":
        draws, = (r for r in read(B/"v114-checks.csv") if r["item"]=="draws")
        assert digest((base/"draws.csv").read_bytes())==draws["sha256"]
    pack = choices(case,base=base)
    frames,audit,_,cap,head,raw,hit,_ = pack
    starts,normal,active,planned,matches = tail_inputs(case,pack,base)
    for turn,first in enumerate(starts):
        first = int(first)
        length = int((starts[turn+1] if turn+1<len(starts) else len(frames))-first)
        end = length-int(length==cap)
        for policy in POLICIES:
            visits = Counter()
            last,rounds,pos,accepted,scalar,used = -8,0,0,0,0,False
            recycled,proposed,kept = 0,0,0
            while pos<end:
                i = first+pos
                low = rounds>=16 and pos*2<rounds*5
                room = pos+8<=cap
                gap = i-last
                tail = low and room and 1<=gap<7
                bypass = tail and planned[last,gap]==1 and 0<=audit[i,2]<.75 and head[i,2]>.5
                take = tail and reuse(policy,raw[last,0,3::2][:gap],frames["token"][last+1:i+1],
                                      planned[last,gap],used)
                assert not (take and bypass)
                if bypass or not room:
                    width = 1
                    scalar += int(bypass)
                elif take:
                    width = int(planned[last,gap])
                else:
                    width = int(active[i] if low else normal[i])
                # Score only the now-selected batch. A rejected position
                # contributes the target correction, just like live replay.
                if take:
                    n = min(width,1+int(matches[last,gap]))
                    recycled += 1
                    proposed += width-1
                    kept += n-1
                    used = True
                elif width==1 and (bypass or not room):
                    n = 1
                else:
                    n = min(width,1+int(hit[i,0]))
                    last,used = i,False
                if policy=="control" and case=="agent":
                    assert (int(audit[i,12]),int(audit[i,13]))==(-2 if bypass else width,n)
                assert width in WIDTHS and 1<=n<=width
                rounds += 1
                pos += n
                accepted += n-1
                visits[width] += 1
            assert pos==end
            yield dict(case=case,turn=turn,policy=policy,rounds=rounds,accepted=accepted,
                       skips=scalar+recycled,scalar=scalar,reused=recycled,proposed_tail=proposed,
                       accepted_tail=kept,**{f"w{w}":visits[w] for w in WIDTHS})


def prices(rows):
    return cost(rows,version=114,flag=None)


def check():
    for policy in POLICIES:
        assert not reuse(policy,[1,2],[3,2],2,False)
        assert not reuse(policy,[1,2],[1,2],1,False)
        assert reuse(policy,[1,2],[1,2],2,False)==(policy!="control")
        assert reuse(policy,[1,2],[1,2],3,True)==(policy=="chain")
    rows = read(B/"v115-suffix.csv")
    live = read(B/"v115-prices.csv")
    assert len(rows)==len(POLICIES)*10 and len(live)==4*len(rows)
    assert live==[{k:str(v) for k,v in r.items()} for r in prices(rows)]
    for case,turns in (("agent",4),("fixed",6)):
        for policy in POLICIES:
            chosen = [r for r in rows if r["case"]==case and r["policy"]==policy]
            assert [int(r["turn"]) for r in chosen]==list(range(turns))
            for r in chosen:
                assert int(r["skips"])==int(r["scalar"])+int(r["reused"])
                assert 0<=int(r["accepted_tail"])<=int(r["proposed_tail"])<=6*int(r["reused"])
                if policy=="pair":
                    assert r["reused"]==r["proposed_tail"]
                assert 0<=int(r["scalar"])<=int(r["w1"])
                assert 0<=int(r["reused"])<=int(r["rounds"])-int(r["w1"])
                assert int(r["reused"])<=int(r["proposed_tail"])
                assert int(r["accepted_tail"])<=int(r["accepted"])
                if policy=="control":
                    assert int(r["reused"])==0
            group = [r for r in live if r["case"]==case and r["policy"]==policy]
            labels = list(dict.fromkeys(r["label"] for r in group))
            assert len(labels)==4
            print(case,policy,"rounds, accepted, scalar, reused, proposed and accepted tail",
                  *(sum(int(r[k]) for r in chosen) for k in ("rounds","accepted","scalar","reused",
                                                              "proposed_tail","accepted_tail")))
            for key in ("zero_ms","nominal_ms","full_ms"):
                values = [sum(float(r["base_ms"])-float(r[key]) for r in group if r["label"]==label)
                          for label in labels]
                assert policy!="control" or max(map(abs,values))<.001
                print(key,"saved ms by start",*(round(v,3) for v in values))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export needs the private proposal files.")
    if sys.argv[1:]:
        rows = list(screen("agent"))+list(screen("fixed"))
        save(115,"suffix",rows)
        save(115,"prices",list(prices(rows)))
    check()
