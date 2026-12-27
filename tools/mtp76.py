"""Price an autoregressive proposal head at measured turn-specific target costs.

This diagnostic uses no token identities and makes no scheduling decisions.
The per-slot allowance pays for every operation outside target verification.
"""
import sys

from opening58 import B, WIDTHS, read
from sweep76 import save


def budget(version,case,name,policy,turns,rounds,head_ms):
    follow = policy=="follow"
    active = turns[1:] if follow else turns
    visible = sum(int(t["visible"]) for t in active)
    intervals = visible-len(active)
    service = sum(int(t["visible"])-1+int(t["eos"]) for t in active)
    # An EOS consumes a target draw but adds no visible interval.
    assert service==sum(int(t["rounds"])+int(t["accepted"]) for t in active)
    wait = sum(float(t["ttft_ms"]) for t in active) if follow else 0.
    goal = 200 if follow else 300 if case=="agent" else 316
    time_ms = 1000*(visible if follow else intervals)/goal-wait
    assert time_ms>0
    for width in WIDTHS[1:]:
        # Fractional rounds ignore padding and boundary effects. Weight
        # each observed verification cost by the work of its own turn.
        target = 0.
        samples = 0
        for i,t in enumerate(active,int(follow)):
            r, = [r for r in rounds if int(r["run"])==i and int(r["width"])==width]
            n = int(r["rounds"])
            target += (int(t["visible"])-1+int(t["eos"]))*float(r["verify_ms"])/n
            samples += n
        target /= service
        # Hold the target price constant and allow no rejection. A serial
        # predictor would need one invocation per proposed position.
        max_ms = (time_ms*width/service-target)/(width-1)
        # Reprice only the output matvec at a measured one-row cost.
        # No predictor layers, state updates, sampling or rollback included.
        cost = target+head_ms*(width-1)
        needed = cost*service/time_ms
        yield dict(version=version,case=case,label=name,policy=policy,width=width,samples=samples,
                   service=service,visible=visible,goal=goal,wait_ms=round(wait,6),budget_ms=round(time_ms,6),
                   target_ms=round(target,6),max_other_ms_per_proposal=round(max_ms,6),
                   reference_head_ms=round(head_ms,6),remaining_ms=round(max_ms-head_ms,6),
                   required_commits_per_round=round(needed,6),
                   required_accepted_fraction=round((needed-1)/(width-1),6))


def screen(version,flag):
    trials = read(B/f"v{version}-trials.csv")
    rounds = read(B/f"v{version}-rounds.csv")
    head, = [r for r in read(B/f"v{version}-verification.csv") if r["kernel"]=="signedHead" and r["width"]=="1"]
    assert int(head["calls"])==944
    price = int(head["kernel_ns"])/int(head["calls"])/1e6
    for name in dict.fromkeys(r["label"] for r in trials if int(r[flag])):
        group = [r for r in trials if r["label"]==name]
        widths = [r for r in rounds if r["label"]==name]
        case = group[0]["case"]
        assert len(group)==(4 if case=="agent" else 6)
        for policy in (("stream","follow") if case=="agent" else ("stream",)):
            yield from budget(version,case,name,policy,group,widths,price)


def all_rows():
    for v,flag in ((74,"six_chunks"),(76,"drain_sweep")):
        yield from screen(v,flag)


def check():
    data = list(all_rows())
    assert len(data)==60 and [{k:str(v) for k,v in r.items()} for r in data]==read(B/"v76-mtp.csv")
    for case,policy in (("agent","stream"),("agent","follow"),("fixed","stream")):
        for w in WIDTHS[1:]:
            rows = [r for r in data if r["case"]==case and r["policy"]==policy and r["width"]==w]
            assert len(rows)==4
            def interval(k):
                a = [r[k] for r in rows]
                return (round(min(a),4),round(max(a),4))
            print(case,policy,w,*(interval(k) for k in ("target_ms","max_other_ms_per_proposal",
                                                      "remaining_ms","required_accepted_fraction")))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("mtp",list(all_rows()))
    else:
        assert len(sys.argv)==1
    check()
