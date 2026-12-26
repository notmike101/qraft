"""Cross-check v34 demand and evictions against a matched v33 conversation."""
import json
from pathlib import Path

import numpy as np

from age34 import replay
from compare16 import process, signatures
from compare18 import compare
from demand21 import read
from expert13 import capacities, simulate


def check(reference="agent33-reduce", candidate="agent34-aging"):
    if not __debug__:
        raise RuntimeError("enable assertions")
    path = str(Path("results") / (candidate + "-routes.bin"))
    compare([reference, candidate], True, ("--row-aging", "--audit-experts", path))
    baseline, original = process(reference)
    folder, record = process(candidate)
    args = record["args"][1:]
    assert args.count("--row-aging") == args.count("--audit-experts") == 1
    args.remove("--row-aging")
    audit = args.index("--audit-experts")
    assert args[audit + 1] == path
    del args[audit:audit+2]
    previous = original["args"][1:]
    for flags in (args, previous):
        flags[flags.index("--agent-session") + 1] = "history"
    assert args == previous
    assert signatures(folder, "row_aging=") == ["row_aging=1 credit=once retention=.999"]
    assert not signatures(baseline, "row_aging=")
    common = ("widths_123468 ", "kv_misses=", "agent_done=", "expert_cache ", "ranked_banks ")
    assert signatures(folder, common) == signatures(baseline, common)
    before, after = [json.loads((p / "agent.json").read_bytes()) for p in (baseline, folder)]
    for a, b in zip(before["turns"], after["turns"], strict=True):
        for k in ("input", "added", "cached", "occupied", "visible", "eos", "accepted",
                  "proposed", "rounds", "kv_bytes"):
            assert a[k] == b[k], (k, a[k], b[k])
    parts, cap, sizes, budget, observed, prior, hist = read(candidate)
    prior = (prior + .001 * hist) / 1.001
    assert np.array_equal(capacities(prior, sizes, budget, 160), cap)
    # Use only the recorded candidate routes for both simulations. Confirm
    # that the older policy recovers the actual v33 totals on every turn.
    control = simulate(parts, cap, prior, 96)
    predicted = replay(parts, cap, prior, 96, .999, "row", "once")
    assert np.array_equal(predicted[::2] + predicted[1::2], observed)
    print("policy,turn,misses,input_bytes,verify_bytes,total_bytes")
    for name, data, counts in (("v33", before, control), ("v34", after, predicted)):
        combined = counts[::2] + counts[1::2]
        for i, turn in enumerate(data["turns"]):
            assert combined[i].sum() == turn["misses"]
            assert combined[i] @ sizes == turn["expert_bytes"]
            print(name, i, turn["misses"], counts[2*i] @ sizes,
                  counts[2*i+1] @ sizes, turn["expert_bytes"], sep=",")
        print(name, "total", counts.sum(), counts[::2].sum(0) @ sizes,
              counts[1::2].sum(0) @ sizes, counts.sum(0) @ sizes, sep=",")


if __name__ == "__main__":
    check()
