"""Compare elapsed generation time and work at the exact 150K benchmark."""
import csv
from pathlib import Path
from statistics import mean


def read(name):
    with (Path("benchmarks") / name).open() as f:
        return list(csv.DictReader(f))


def report(previous=("v44", "split"), current=("v45", "source")):
    fixed = read("coding150k.csv")
    prefill = read(current[0]+"-prefill.csv")
    widths = read(current[0]+"-fixed-widths.csv")
    candidates = {}
    for version, suffix in (previous, current):
        streams = [r for r in fixed if r["build"] == version]
        assert len(streams) == 12
        for start in "AB":
            label = f"v4-{version}-live-{suffix}-{start.lower()}"
            part = [r for r in streams if r["start"] == start]
            assert [int(r["seed"]) for r in part] == list(range(16, 22))
            assert all(int(r["prompt_tokens"]) == 150000 and int(r["eos"]) == 1 for r in part)
            assert [int(r["cached"]) for r in part] == [0, 150000, 150000, 150000, 150000, 150000]
            segments = [r for r in prefill if r["label"] == label]
            pos = 0
            for r in segments:
                pos += int(r["segment_tokens"])
                assert pos == int(r["end_pos"])
                assert abs(float(r["prefill_ms"]) - float(part[0]["prefill_ms"])) < .001
                assert abs(float(r["first_token_ms"]) - float(part[0]["ttft_ms"])) < .001
            assert pos == 150000
            work = [r for r in widths if r["label"] == label]
            assert [int(r["width"]) for r in work] == [1, 2, 3, 4, 6, 8]
            for key in ("rounds", "accepted"):
                assert sum(int(r[key]) for r in work) == sum(int(r[key]) for r in part)
            assert sum((int(r["width"]) - 1) * int(r["rounds"]) for r in work) == sum(
                int(r["proposals"]) for r in part)
        candidates[version] = streams
        ms = sum(float(r["stream_ms"]) for r in streams)
        n = sum(int(r["visible"]) - 1 for r in streams)
        assert n == 4250
        print(version, "pooled", round(1000*n/ms, 4), "ms to save across both starts",
              round(ms - 1000*n/305.351, 3), "expert/KV bytes",
              *(sum(int(r[k]) for r in streams) for k in ("link_bytes", "kv_link_bytes")))
    print(f"seed {previous[0]}_tps {current[0]}_tps {current[0]}_ms_per_round "
          "budget_ms_per_round worst_gap_to_300_ms")
    for seed in range(16, 22):
        rates = []
        ref = None
        for rows in candidates.values():
            pair = [r for r in rows if int(r["seed"]) == seed]
            assert len(pair) == 2
            for r in pair:
                key = (int(r["visible"]), r["output_ids_sha256"])
                if ref is None:
                    ref = key
                assert key == ref
            times = [float(r["stream_ms"]) for r in pair]
            n = ref[0] - 1
            rates.append(1000*n/mean(times))
        rounds = int(pair[0]["rounds"])
        assert rounds == int(pair[1]["rounds"])
        budget = 1000*n/300
        print(seed, *(round(v, 3) for v in (*rates, mean(times)/rounds, budget/rounds, max(0, max(times)-budget))))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    report()
