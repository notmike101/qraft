"""Derive the new time budgets from the published v57 rows, without running inference."""
import csv
from pathlib import Path
from statistics import mean
import sys

B = Path(__file__).resolve().parents[1] / "benchmarks"
AGENT = "agent57-cache-packed"


def rows(name, key, value):
    with (B / name).open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r[key] == value]


def budget(label, seconds, target):
    print(f"{label:26s} {seconds:9.3f} {target:9.3f} {seconds-target:9.3f} "
          f"{100*(1-target/seconds):8.2f}%")


def main():
    fixed = rows("coding150k.csv", "build", "v57")
    agent = rows("sessions.csv", "session", AGENT)
    widths = rows("v57-session-widths.csv", "label", AGENT)
    assert [(r["start"], int(r["seed"])) for r in fixed] == [
        (start, seed) for start in "AB" for seed in range(16, 22)]
    assert all(int(r["prompt_tokens"]) == 150000 and int(r["eos"]) == 1 for r in fixed)
    assert [int(r["cached"]) for r in fixed] == [0, *([150000] * 5)] * 2
    assert [int(r["turn"]) for r in agent] == [0, 1, 2, 3]
    assert int(agent[0]["input"]) == 192574 and int(agent[0]["cached"]) == 0
    assert int(agent[-1]["occupied"]) == 199194
    assert [int(t["visible"]) for t in agent] == [1536, 612, 1185, 1182]

    prefill = mean(float(r["prefill_ms"]) for r in fixed if r["cached"] == "0") / 1000
    fixed_tps = 1000 * sum(int(r["visible"])-1 for r in fixed) / sum(float(r["stream_ms"]) for r in fixed)
    intervals = sum(int(t["visible"])-1 for t in agent)
    generation = sum(float(t["last_ms"])-float(t["ttft_ms"]) for t in agent) / 1000
    followup_tokens = sum(int(t["visible"]) for t in agent[1:])
    followup = sum(float(t["last_ms"]) for t in agent[1:]) / 1000
    rounds = sum(int(t["rounds"]) for t in agent)
    assert [int(t["width"]) for t in widths] == [1, 2, 3, 4, 6, 8]
    assert sum(int(t["rounds"]) for t in widths) == rounds
    verification = sum(float(t["verify_ms"]) for t in widths)
    narrow = sum(float(t["verify_ms"]) for t in widths if int(t["width"]) <= 2)

    print("v57 published baseline only. Times in seconds. Overlapping rows must not be added.")
    print(f"{'Workload':26s} {'Current':>9s} {'Target':>9s} {'Save':>9s} {'Cut':>9s}")
    budget("150K fresh mean", prefill, 100)
    budget("192,574 fresh", float(agent[0]["prefill_s"]), 135)
    budget("Agent streaming at 300", generation, intervals/300)
    budget("Agent stretch at v57 rate", generation, intervals/fixed_tps)
    budget("Follow-ups at 200", followup, followup_tokens/200)
    print(f"Visible tok/s: fixed {fixed_tps:.3f}, agent {intervals/generation:.3f}")
    print(f"Follow-ups including TTFT: {followup_tokens/followup:.3f} tok/s")
    print(f"Widths 1 and 2: {100*narrow/verification:.2f}% of target verification time")
    print(f"Time budget at {rounds} rounds: {1000*intervals/300/rounds:.3f} ms/round for 300 tok/s")


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 1:
        raise SystemExit("Run python tools/goal_budget.py with assertions enabled.")
    main()
