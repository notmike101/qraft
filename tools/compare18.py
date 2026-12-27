"""Audit equal visible work when the speculative schedule changes."""
import argparse
import csv
from pathlib import Path
from collections import Counter
from compare16 import process, signatures


def histogram(folder, rows):
    buckets = [dict(x.split("=") for x in line.split()[1:])
               for line in signatures(folder, "width_cost ")]
    assert set(int(b["run"]) for b in buckets) == set(range(len(rows)))
    counts = Counter()
    for i, row in enumerate(rows):
        chunk = [b for b in buckets if int(b["run"]) == i]
        widths = {int(b["width"]): int(b["rounds"]) for b in chunk}
        assert len(widths) == len(chunk) and set(widths) <= {1,2,3,4,6,8}
        assert sum(widths.values()) == int(row["rounds"])
        assert sum((w-1)*n for w,n in widths.items()) == int(row["proposals"])
        assert sum(int(b["accepted"]) for b in chunk) == int(row["accepted"])
        for b in chunk:
            w = int(b["width"])
            assert 0 <= int(b["accepted"]) <= (w-1)*widths[w]
            assert 0 < float(b["verify_ms"]) <= float(b["total_ms"])
        counts.update(widths)
    return counts


def standard(args, ignore=()):
    # Only the policy and the draft scratch allocation may change.
    command = iter(args[1:])
    kept = []
    for arg in command:
        if arg in ("--width-ms","--marginal-rate","--agent-session"):
            next(command)
        elif arg != "--draft-workspace" and arg not in ignore:
            kept.append(arg)
    return kept


def compare(labels, agent=False, ignore=(), *, draft_rows=None, agent_turns=4):
    ref = None
    for label in labels:
        folder,meta = process(label)
        args = meta["args"]
        assert ("--agent-session" in args) == agent and "--split-fill" in args
        vi = args.index("--vocab")+1
        assert args.count("--vocab")==1
        assert args[vi] == ("65536" if draft_rows is None else str(draft_rows[label]))
        if draft_rows is not None:
            args = args.copy()
            args[vi] = "explicitly checked draft rows"
        if agent:
            with (folder/"turns.csv").open() as f:
                turns = list(csv.DictReader(f))
            rows = []
            for t, line, phase_line in zip(turns,signatures(folder,"run="),
                                           signatures(folder,"per_round_ms "),strict=True):
                r = dict(x.split("=") for x in line.split())
                draft, verify = phase_line.split()[1:3]
                r.update(draft_ms=draft,verify_ms=verify,misses=t["misses"],
                         kv_misses=int(t["kv_bytes"])//8192,
                         visible_ms=float(t["last_ms"])-float(t["ttft_ms"]))
                rows.append(r)
        else:
            with (folder/"timings.csv").open() as f:
                rows = list(csv.DictReader(f))
        assert len(rows) == (agent_turns if agent else 6)
        assert all(int(r["seed"]) == 16+i and int(r["free"]) >= 640*2**20
                   for i,r in enumerate(rows))
        extra = None
        if agent:
            inputs = Path(args[args.index("--agent-session")+1])
            extra = {p.name:p.read_bytes() for p in inputs.iterdir() if p.is_file()}
        else:
            assert all(int(r["eos"]) == 1 for r in rows)
            assert sum(int(r["visible"]) for r in rows) == 2131
            if "--fresh" in args:
                assert len(signatures(folder,"cached=0 evaluated=150000")) == 1
                assert len(signatures(folder,"cached=150000 evaluated=0")) == 5
            else:
                assert len(signatures(folder,"cached=150000 evaluated=0")) == 6
                assert len(signatures(folder,"diagnostic_fixture=read tokens=150000")) == 1
        assert len(signatures(folder,"generated_ids ")) == len(rows)
        sig = (standard(args,ignore), signatures(folder,("generated_ids ","prompt_ids ","diagnostic_fixture=",
                "cached=")), (folder/"out.txt").read_bytes(), extra,
               [(r["seed"],r["visible"],r["eos"]) for r in rows])
        if ref is None:
            ref = sig
        assert sig == ref, label
        counts = histogram(folder,rows) if signatures(folder,"width_cost ") else {}
        def total(k):
            return sum(float(r[k]) for r in rows)
        def phase(k):
            return round(sum(float(r[k])*int(r["rounds"]) for r in rows),1)
        print(label, "pooled",round(1000*(total("visible")-len(rows))/total("visible_ms"),4),
              "low", round(min(float(r["gen_tps"]) for r in rows),2),
              "rounds/proposed/accepted/misses/kv",*[int(total(k)) for k in
              ("rounds","proposals","accepted","misses","kv_misses")],
              "draft/verify ms",phase("draft_ms"),phase("verify_ms"),
              "free MiB",min(int(r["free"]) for r in rows)/2**20,
              "widths",dict(sorted(counts.items())))
    print("Equal input, generated IDs, rendered bytes, seeds and stopping points")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agent", action="store_true")
    p.add_argument("labels",nargs="+")
    a = p.parse_args()
    compare(a.labels,a.agent)
