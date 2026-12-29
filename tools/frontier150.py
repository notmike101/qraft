"""Offline hindsight pricing only. Never export a schedule or feed this to the engine."""
from collections import Counter
import csv
from math import isfinite
from pathlib import Path
import sys

from opening58 import B, WIDTHS, digest, read, tokens
from tiles94 import save


def minimum(matches, cap, prices):
    """Cheapest suffix from each anchor. Return only total cost and round count."""
    end = len(matches)
    assert 0 < end <= cap and 1 in prices and set(prices)<=set(WIDTHS)
    assert all(isfinite(x) and x>0 for x in prices.values())
    best = [(0.,0)]*(end+1)
    for pos in reversed(range(end)):
        assert 0<=matches[pos]<8
        candidates = []
        for width,price in prices.items():
            if width>1 and pos+8>cap:
                continue
            # A successful prefix is followed by a correction unless EOS or cap intervenes.
            after = min(end,pos+min(width,1+matches[pos]))
            cost,rounds = best[after]
            candidates.append((price+cost,rounds+1))
        best[pos] = min(candidates)
    return best[0]


def audit(case):
    if case=="agent":
        base = Path("profiles/v149-session")
        # session149 already checked the trace log against this source.
        from session149 import SOURCE
        log,draws = Path("results")/SOURCE/"log.txt",base.with_suffix(".csv")
        expected, = (r for r in read(B/"v149-checks.csv") if r["item"]=="draws")
        assert digest(draws.read_bytes())==expected["sha256"]
    else:
        base = Path("results/v62-audit-fixed")
        log,draws = base/"log.txt",base/"draws.csv"
    ids = [tokens(s) for s in log.read_text().splitlines() if s.startswith("generated_ids ")]
    assert len(ids)==(4 if case=="agent" else 6)
    groups = [[] for _ in ids]
    with draws.open(newline="") as f:
        for r in csv.reader(f):
            turn,pos = int(r[0]),int(r[1])
            assert 0<=turn<len(ids) and pos==len(groups[turn])
            groups[turn].append((int(r[3]),int(r[12]),int(r[13])))
    return list(zip(ids,groups,strict=True))


def control(frames, cap, end):
    visits,accepted = Counter(),Counter()
    pos = skips = 0
    for i,(hit,width,keep) in enumerate(frames):
        if i!=pos or i==end:
            assert width==keep==0
            continue
        if width==-2:
            skips += 1
            width = 1
        assert width in WIDTHS and (width==1 or i+8<=cap)
        assert keep==min(width,1+hit) and pos+keep<=end
        visits[width] += 1
        accepted[width] += keep-1
        pos += keep
    assert pos==end
    return visits,accepted,skips


def estimate(reply, bins, turn, record):
    case = reply["case"]
    cap = 1536 if case=="agent" else 512
    sha,frames = record
    visible = int(reply["visible"])
    end = visible+int(reply["eos"])-1
    assert len(frames)==visible and sha==reply["output_ids_sha256"]
    assert end==len(frames)-int(visible==cap)
    visits,accepted,skips = control(frames,cap,end)
    assert (sum(visits.values()),sum(accepted.values()),skips)==tuple(
        int(reply[k]) for k in ("rounds","accepted","skips"))
    assert len(bins)==len(WIDTHS) and {int(r["width"]) for r in bins}==set(WIDTHS)
    total,verify = {},{}
    for r in bins:
        w = int(r["width"])
        assert visits[w]==int(r["rounds"]) and accepted[w]==int(r["accepted"])
        if visits[w]:
            total[w] = float(r["total_ms"])/visits[w]
            verify[w] = float(r["verify_ms"])/visits[w]
    base = sum(visits[w]*total[w] for w in total)
    target = sum(visits[w]*verify[w] for w in verify)
    assert abs(target-float(reply["verify_ms"]))<.001
    assert abs(base-sum(float(reply[k]) for k in
                        ("draft_ms","verify_ms","sample_ms","rollback_ms","publish_ms")))<.004
    # Optimistic ability to take the scalar bypass on demand. Fixed has no
    # skips, so use the observed width-one price there, without a discount.
    if skips:
        total[1] = min(total[1],float(reply["skipped_ms"])/skips)
    hits = [h for h,_,_ in frames[:end]]
    priced,rounds = minimum(hits,cap,total)
    stripped,count = minimum(hits,cap,verify)
    assert priced<=base+.001 and stripped<=target+.001
    return dict(label=reply["label"],case=case,turn=turn,intervals=visible-1,
                control_rounds=sum(visits.values()),priced_rounds=rounds,verify_rounds=count,
                control_ms=round(base,5),target_ms=round(target,5),
                priced_ms=round(priced,5),verify_ms=round(stripped,5))


def rows():
    raw = {case:audit(case) for case in ("agent","fixed")}
    timings = read(B/"v149-rounds.csv")
    for r in read(B/"v149-trials.csv"):
        turn = int(r["seed"])-16
        bins = [a for a in timings if a["label"]==r["label"] and int(a["run"])==turn]
        yield estimate(r,bins,turn,raw[r["case"]][turn])


def check():
    data = read(B/"v150-frontier.csv")
    trials = read(B/"v149-trials.csv")
    assert len(data)==len(trials)==40
    for r,t in zip(data,trials,strict=True):
        assert (r["label"],r["case"],int(r["turn"]))==(t["label"],t["case"],int(t["seed"])-16)
        assert int(r["intervals"])==int(t["visible"])-1
        assert int(r["control_rounds"])==int(t["rounds"])
        for k in ("priced_rounds","verify_rounds"):
            assert 0<int(r[k])<=int(t["visible"])
        assert 0<float(r["priced_ms"])<=float(r["control_ms"])+.001
        assert 0<float(r["verify_ms"])<=float(r["target_ms"])+.001
        assert abs(float(r["target_ms"])-float(t["verify_ms"]))<.001
        assert abs(float(r["control_ms"])-sum(float(t[k]) for k in
                   ("draft_ms","verify_ms","sample_ms","rollback_ms","publish_ms")))<.004
    print("Modeled round times only. Control / hindsight / verification only, seconds and rounds")
    for label in dict.fromkeys(r["label"] for r in data):
        group = [r for r in data if r["label"]==label]
        assert [int(r["turn"]) for r in group]==list(range(4 if label.startswith("agent") else 6))
        def total(k):
            return sum(float(r[k]) for r in group)
        print(label,*(round(total(k+"_ms")/1000,4) for k in ("control","priced","verify")),
              *(int(total(k+"_rounds")) for k in ("control","priced","verify")),
              "budget s",round(total("intervals")/(300 if label.startswith("agent") else 316),4))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Use export only with both private audits.")
    if sys.argv[1:]:
        save(150,"frontier",list(rows()))
    check()
