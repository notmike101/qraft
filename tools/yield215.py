"""Offline scalar bypass using the realized value of earlier fresh drafts."""
from collections import Counter,defaultdict
from pathlib import Path
import sys

from calibration69 import cost
from opening58 import B,WIDTHS,digest,read
import replay62
from replay62 import COST,choices,tail_inputs
from tiles94 import save

POLICIES = ("control","draw","coarse","mass","age")
CREDIT = 1.25  # existing v62 nominal draft expense in ms


class Evidence:
    def __init__(self):
        self.seen = self.skipped = 0
        self.net = 0.

    def observe(self,width,accepted):
        assert width in WIDTHS and 0<=accepted<width
        self.net += 5*accepted-(COST[width]-COST[1]+CREDIT)
        self.seen += 1

    def bypass(self):
        # Allow four ms of prior value to a fresh draft. Sample again
        # after seven consecutive skips to avoid locking in early noise.
        if self.seen<8 or self.net>=-4 or self.skipped>=7:
            self.skipped = 0
            return False
        self.skipped += 1
        return True


def decide(policy,history,planned,mass,draw,gap):
    assert 1<=gap<=6 and planned in WIDTHS and planned<=8-gap
    assert policy in POLICIES and 0<=draw<=1
    if planned==1 and 0<=mass<.75 and draw>.5:
        return True,None
    if policy=="control" or mass<0:
        return False,None
    if policy=="draw":
        return planned==1 and draw>.75,None
    key = (min(planned,3),int(draw*4))
    if policy=="mass":
        key += (mass>=.5,)
    if policy=="age":
        key += (gap>2,)
    evidence = history[key]
    return evidence.bypass(),evidence


def screen(case):
    base = replay62.ROOT/("v65-audit-agent" if case=="agent" else "v62-audit-fixed")
    if case=="agent":
        for version in (147,209):
            check, = (r for r in read(B/f"v{version}-checks.csv") if r["item"]=="draws")
            assert digest((base/"draws.csv").read_bytes())==check["sha256"]
    for file in ("reuse.csv","first.csv","pred.csv"):
        assert (base/file).is_file(), "Run the v65 and v62 offline proposal replays first"
    pack = choices(case,base=base)
    frames,audit,_,cap,head,_,hit,_ = pack
    starts,normal,active,planned,_ = tail_inputs(case,pack,base)
    reference = [r for r in read(B/"v209-trials.csv") if r["case"]==case]
    for turn,first in enumerate(starts):
        tokens = " ".join(map(str,frames["token"][frames["turn"]==turn]))
        assert {r["output_ids_sha256"] for r in reference[turn::len(starts)]}=={digest(tokens.encode())}
        first = int(first)
        length = int((starts[turn+1] if turn+1<len(starts) else len(frames))-first)
        end = length-int(length==cap)
        for policy in POLICIES:
            history = defaultdict(Evidence)
            visits = Counter()
            last = -8
            rounds = pos = skips = extra = observations = 0
            while pos<end:
                i = first+pos
                gap = i-last
                low = rounds>=16 and pos*2<rounds*5
                room = pos+8<=cap
                bypass,record = False,None
                if low and room and 1<=gap<7:
                    args = (int(planned[last,gap]),float(audit[i,2]),float(head[i,2]),gap)
                    bypass,record = decide(policy,history,*args)
                    if bypass and not decide("control",{},*args)[0]:
                        extra += 1
                if bypass or not room:
                    width,n = 1,1
                    skips += int(bypass)
                else:
                    # Only fresh calls have a new proposal and measured outcome.
                    width = int(active[i] if low else normal[i])
                    last = i
                    n = min(width,1+int(hit[i,0]))
                    if record is not None:
                        record.observe(width,n-1)
                        observations += 1
                if policy=="control" and case=="agent":
                    assert (-2 if bypass else width,n)==tuple(audit[i,12:14])
                rounds += 1
                visits[width] += 1
                pos += n
            assert pos==end
            yield dict(case=case,turn=turn,policy=policy,rounds=rounds,accepted=pos-rounds,
                       skips=skips,extra=extra,observations=observations,
                       **{f"w{w}":visits[w] for w in WIDTHS})


def prices(rows):
    return list(cost(rows,version=209,flag=None))


def check():
    rows = read(B/"v215-yield.csv")
    data = read(B/"v215-prices.csv")
    assert len(rows)==10*len(POLICIES)
    assert data==[{k:str(v) for k,v in r.items()} for r in prices(rows)]
    for case in ("agent","fixed"):
        for policy in POLICIES:
            group = [r for r in rows if r["case"]==case and r["policy"]==policy]
            assert [int(r["turn"]) for r in group]==list(range(4 if case=="agent" else 6))
            for row in group:
                assert 0<=int(row["extra"])<=int(row["skips"])<=int(row["w1"])
                assert int(row["observations"])<=int(row["rounds"])-int(row["skips"])
            priced = [r for r in data if r["case"]==case and r["policy"]==policy]
            labels = list(dict.fromkeys(r["label"] for r in priced))
            assert len(labels)==4
            print(case,policy,*(sum(int(r[k]) for r in group) for k in ("rounds","skips","extra","observations")))
            for k in ("zero_ms","nominal_ms","full_ms"):
                saved = [sum(float(r["base_ms"])-float(r[k]) for r in priced if r["label"]==label) for label in labels]
                if policy=="control":
                    assert max(map(abs,saved))<.001
                elif max(map(abs,saved))>.001:
                    print(k,*(round(v,3) for v in saved))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] and (sys.argv[1]!="export" or len(sys.argv)>3):
        raise SystemExit("Enable assertions. Optional export [archive results directory].")
    if sys.argv[1:]:
        if len(sys.argv)==3:
            replay62.ROOT = Path(sys.argv[2])
        rows = list(screen("agent"))+list(screen("fixed"))
        save(215,"yield",rows)
        save(215,"prices",prices(rows))
    check()
