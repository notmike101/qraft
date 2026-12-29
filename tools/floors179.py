"""Locate the fixed-reply floor relative to unchanged v147 policy starts."""
from statistics import median
import sys

from opening58 import B, WIDTHS, read
from request_pairs import starts, stream
import trials147
import trials148
import trials149
import trials154
import trials161
import trials179
from tiles94 import save


def fixed():
    # Compare fixed runs that use the same inherited flags. The v147
    # treatment is the control in the five subsequent experiments.
    policy = trials147.PAIRS
    expected = policy.inherited+policy.common+policy.flags
    reference = {}
    for run in (trials147,trials148,trials149,trials154,trials161,trials179):
        series = run.PAIRS
        version = series.version
        widths = read(B/f"v{version}-rounds.csv")
        for label,agent,on,turns in starts(series):
            if agent or (version!=179 and on!=(version==147)):
                continue
            candidate = version==179 and on
            assert series.inherited+series.common+(series.flags if on else ())==(
                expected+(("--parity-prompt",) if candidate else ()))
            for i,turn in enumerate(turns):
                stages = {int(r["width"]):r for r in widths if r["label"]==label and int(r["run"])==i}
                assert sorted(stages)==WIDTHS
                counts = tuple((r["rounds"],r["accepted"]) for _,r in sorted(stages.items()))
                key = tuple(turn[k] for k in ("visible","eos","output_ids_sha256","expert_bytes",
                            "kv_bytes","rollbacks","rounds","accepted","proposals"))
                assert reference.setdefault(i,(counts,key))==(counts,key)
                times = {f"w{w}_ms":float(stages[w]["verify_ms"]) for w in WIDTHS}
                assert abs(sum(times.values())-float(turn["verify_ms"]))<0.001
                elapsed = float(turn["last_ms"])-float(turn["ttft_ms"])
                spare = (int(turn["visible"])-1)*1000/300-elapsed
                yield dict(version=version,label=label,candidate=int(candidate),seed=i+16,
                           tps=round(stream([turn]),6),elapsed_ms=round(elapsed,6),
                           spare_ms=round(spare,6),verify_ms=round(sum(times.values()),6),**times)


def report(data):
    for seed in range(16,22):
        group = [r for r in data if r["seed"]==seed]
        baseline = [r for r in group if r["candidate"]==0]
        assert len(baseline)==12 and len(group)==14
        print(seed,"reference passes",sum(r["spare_ms"]>=0 for r in baseline),
              "of 12, min/median/max ms to spare",
              *(round(fn(r["spare_ms"] for r in baseline),3) for fn in (min,median,max)))
        for r in group:
            if r["version"]==179 and r["candidate"]:
                diff = lambda k: round(r[k]-median(x[k] for x in baseline),3)
                print(r["label"],"spare ms",r["spare_ms"],"extra ms vs historical median",
                      *(diff(k) for k in ("elapsed_ms","verify_ms","w1_ms","w2_ms","w3_ms","w4_ms","w6_ms","w8_ms")))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Use assertions. Export reconstructs the table from published trials.")
    data = list(fixed())
    if sys.argv[1:]:
        save(179,"floor",data)
    assert [{k:str(x) for k,x in r.items()} for r in data]==read(B/"v179-floor.csv")
    report(data)
