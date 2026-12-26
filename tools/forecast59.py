"""Offline sensitivity screen. Only the two scalar policy settings enter the verifier."""
from collections import Counter, defaultdict
import csv
import io
from pathlib import Path
import subprocess
import sys

from opening58 import B, AGENT, FIXED, WIDTHS, read, process, signatures


def save(name, rows):
    path = B / f"v59-{name}.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def screen(agent):
    ref = AGENT if agent else FIXED
    cap = 1536 if agent else 512
    run = "agent58-cache-audit59" if agent else "v56-draw"
    path = Path("results", run+"-draws.csv" if agent else "v56-draw.csv")
    audit, meta = process(run)
    baseline, _ = process(ref)
    assert Path(meta["args"][meta["args"].index("--audit-draws")+1]) == path
    assert signatures(audit,"generated_ids ") == signatures(baseline,"generated_ids ")
    assert (audit/"out.txt").read_bytes()==(baseline/"out.txt").read_bytes()
    if agent:
        from compare18 import compare
        labels=["agent58-cache-on58",run]
        compare(labels,agent=True,ignore=("--audit-draws",str(path)),draft_rows=dict.fromkeys(labels,26624))
        assert meta["sha256"]==process(labels[0])[1]["sha256"]
        for key in ("widths_123468 ", "expert_cache ", "bank_steps=", "kv_misses=", "cached="):
            assert signatures(audit,key)==signatures(baseline,key)
    raw = subprocess.check_output(["build/wide59/draw_policy.exe",path],text=True)
    plans = defaultdict(dict)
    for r in csv.DictReader(io.StringIO(raw)):
        plans[int(r["weight"]),int(r["rate"])][int(r["turn"]),int(r["pos"])] = int(r["width"])
    assert len(plans)==10
    costs, counts = {}, Counter()
    for r in read(B/"v58-rounds.csv"):
        if r["label"]==ref:
            key = int(r["run"]),int(r["width"])
            costs[key] = float(r["total_ms"])/int(r["rounds"])
            counts[key] = int(r["rounds"])
    replies = [r for r in read(B/"v58-controls.csv") if r["label"]==ref]
    matches = [[] for _ in replies]
    observed = Counter()
    with path.open() as f:
        for row in csv.reader(f):
            turn,pos,agree,live,keep = [int(row[k]) for k in (0,1,3,12,13)]
            assert pos==len(matches[turn]) and 0<=agree<=7
            if live:
                assert live in WIDTHS and keep==min(agree+1,live)
                observed[turn,live] += 1
            matches[turn].append(agree)
    if agent:
        assert observed==counts
    rows = []
    for gated in (0,1):
        for (weight,rate),decisions in plans.items():
            for turn,(refrow,reply) in enumerate(zip(replies,matches,strict=True)):
                assert len(reply)==int(refrow["visible"])
                pos = visits = 0
                widths = Counter()
                # A capped answer ends immediately after its final visible
                # token. An EOS answer has one more sampling decision.
                capped = not int(refrow["eos"])
                assert capped == (len(reply)==cap)
                while pos < len(reply)-int(capped):
                    # The host binary makes all decisions without reading the matches.
                    use = not gated or (visits>=16 and 2*pos<5*visits)
                    plan = decisions if use else plans[0,250]
                    w = plan[turn,pos] if pos+8<=cap else 1
                    visits += 1
                    widths[w] += 1
                    pos += min(w,1+reply[pos])
                assert len(reply)-int(capped)<=pos<=len(reply)
                assert all((turn,w) in costs for w in widths)
                if agent and (weight,rate)==(0,250):
                    assert all(widths[w]==counts[turn,w] for w in WIDTHS)
                millis = sum(costs[turn,w]*count for w,count in widths.items())
                rows.append(dict(case="agent" if agent else "fixed",gated=gated,weight_pct=weight,rate=rate,
                                 turn=turn,visible=len(reply),rounds=widths.total(),estimated_ms=round(millis,5),
                                 **{f"w{w}":widths[w] for w in WIDTHS}))
    return rows


def describe(rows):
    groups = defaultdict(list)
    for row in rows:
        group = row["case"],int(row["gated"]),int(row["weight_pct"]),int(row["rate"])
        assert int(row["turn"])==len(groups[group])
        assert int(row["rounds"])==sum(int(row[f"w{w}"]) for w in WIDTHS)
        groups[group].append(row)
    for (case,gated,weight,rate),part in groups.items():
        assert len(part)==(4 if case=="agent" else 6)
        total = sum(float(r["estimated_ms"]) for r in part)
        base = sum(float(r["estimated_ms"]) for r in groups[case,gated,0,250])
        print(case,gated,weight,rate,sum(int(r["rounds"]) for r in part),round(total,1),round(100*(1-total/base),2))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"],["fixed"]):
        raise SystemExit("use assertions and optionally fixed or export")
    if sys.argv[1:]==["fixed"]:
        describe(screen(False))
    else:
        if sys.argv[1:]:
            save("forecast",screen(False)+screen(True))
        rows = read(B/"v59-forecast.csv")
        assert len(rows)==200
        describe(rows)
