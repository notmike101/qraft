"""Compare v57, the v89 control and paired trials through v223 with the goal, without running inference."""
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


def development(fixed, agent, version, tag, flag, value, description, *, detail=False):
    """Check both starts per workload against the frozen outputs before computing gaps."""
    data = rows(f"v{version}-trials.csv", flag, value)
    engine, = rows(f"v{version}-checks.csv", "item", "engine")
    assert {r["binary_sha256"] for r in data} == {engine["sha256"]}
    assert len(data) == 20 and all(int(r["free"]) >= 640 * 2**20 for r in data)
    cases = {}
    for case, label, reference in (("fixed", f"v{tag}", fixed[:6]),
                                   ("agent", "agent"+tag.replace("-", "-cache-"), agent)):
        group = []
        for suffix in ("", "b"):
            start = [r for r in data if r["label"] == label + suffix]
            assert len(start) == len(reference)
            for i, (r, ref) in enumerate(zip(start, reference)):
                assert r["case"] == case and int(r["seed"]) == 16 + i
                occupied = int(ref["input"] if case == "agent" else ref["prompt_tokens"])
                assert r["cached"] == ref["cached"]
                assert int(r["evaluated"]) + int(r["cached"]) == occupied
                assert r["visible"] == ref["visible"] and r["output_ids_sha256"] == ref["output_ids_sha256"]
                assert int(r["eos"]) == int(ref["eos"] in ("True", "1"))
                assert float(r["last_ms"]) > float(r["ttft_ms"]) > 0
            group.extend(start)
        cases[case] = group

    print(f"\n{description}. Each time is per process. Streaming and follow-ups overlap.")
    print(f"{'Workload':26s} {'Current':>9s} {'Target':>9s} {'Save':>9s} {'Cut':>9s}")
    gates = {}
    for case, label, target in (("fixed", "150K fresh mean", 100), ("agent", "192,574 fresh mean", 135)):
        fresh = [r for r in cases[case] if int(r["cached"]) == 0]
        assert len(fresh) == 2
        prefills = [float(r["prefill_ms"])/1000 for r in fresh]
        gates[case+" prefill"] = mean(prefills)<=target
        budget(label, mean(prefills), target)
        if detail:
            print(f"  Starts {prefills[0]:.4f} and {prefills[1]:.4f} s. "
                  f"Minimum reported free {min(int(r['free']) for r in cases[case])/2**20:.2f} MiB.")

    def stream(group):
        return sum(float(r["last_ms"]) - float(r["ttft_ms"]) for r in group) / 1000

    def intervals(group):
        return sum(int(r["visible"]) - 1 for r in group)

    review = cases["agent"]
    follow = [r for r in review if int(r["cached"])]
    wait_inclusive = sum(float(r["last_ms"]) for r in follow) / 1000
    tokens = sum(int(r["visible"]) for r in follow)
    assert intervals(review) == 2 * 4511 and tokens == 2 * 2979
    budget("Agent streaming at 300", stream(review) / 2, intervals(review) / 2 / 300)
    budget("Follow-ups at 200", wait_inclusive / 2, tokens / 2 / 200)
    replies = cases["fixed"]
    rates = [intervals([r]) / stream([r]) for r in replies]
    print(f"Fixed pooled {intervals(replies)/stream(replies):.3f} / 316 tok/s, "
          f"minimum {min(rates):.6f}, {sum(rate >= 300 for rate in rates)}/12 at 300 or higher")
    print(f"Review {intervals(review)/stream(review):.3f} / 300 tok/s, "
          f"follow-ups {tokens/wait_inclusive:.3f} / 200 tok/s")
    if detail:
        gates.update({"fixed pooled":intervals(replies)/stream(replies)>=316,
                      "fixed individual":min(rates)>=300,
                      "review streaming":intervals(review)/stream(review)>=300,
                      "follow-ups":tokens/wait_inclusive>=200})
        print("Missed long-term timing gates", ", ".join(k for k,ok in gates.items() if not ok) or "none")
    rounds = sum(int(r["rounds"]) for r in review)
    print(f"Long-term target at {rounds/2:g} rounds per review, {stream(review)*1000/rounds:.3f} ms/round "
          f"must fall to {1000*intervals(review)/300/rounds:.3f} at the same round count.")


def main(latest_only=False):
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
    if latest_only:
        return latest(fixed, agent)
    development(fixed, agent, 89, "89-norm89", "pack_norm", "1", "v89 original experimental control")
    development(fixed, agent, 99, "89-keep99", "quad_index", "0", "v89 settings in v99")
    development(fixed, agent, 99, "99-index99", "quad_index", "1", "v99 four-key experiment")
    development(fixed, agent, 103, "89-keep103", "prefill_select", "0", "v89 settings in v103")
    development(fixed, agent, 103, "103-select103", "prefill_select", "1", "v103 concurrent selection")
    development(fixed, agent, 105, "89-keep105", "prompt_taps", "0", "v89 settings in v105")
    development(fixed, agent, 105, "105-taps105", "prompt_taps", "1", "v105 parallel recurrent preparation")
    development(fixed, agent, 108, "105-keep108", "lane_delta", "0", "v105 settings in v108")
    development(fixed, agent, 108, "108-lane108", "lane_delta", "1", "v108 packed inputs")
    development(fixed, agent, 112, "105-keep112", "fold_q6", "0", "v105 settings in v112")
    development(fixed, agent, 112, "112-fold112", "fold_q6", "1", "v112 folded Q6_K")
    development(fixed, agent, 114, "105-keep114", "fold_mixer", "0", "v105 settings in v114")
    development(fixed, agent, 114, "114-mix114", "fold_mixer", "1", "v114 folded residual mixer")
    development(fixed, agent, 117, "114-keep117", "inject_mixer", "0", "v114 settings in v117")
    development(fixed, agent, 117, "117-inject117", "inject_mixer", "1", "v117 injected mixer")
    development(fixed, agent, 121, "117-keep121", "triple_gate", "0", "v117 settings in v121")
    development(fixed, agent, 121, "121-triple121", "triple_gate", "1", "v121 three-tile gate")
    development(fixed, agent, 131, "117-keep131", "pair_values", "0", "v117 settings in v131")
    development(fixed, agent, 131, "131-values131", "pair_values", "1", "v131 paired values")
    development(fixed, agent, 133, "131-keep133", "quad_values", "0", "v131 settings in v133")
    development(fixed, agent, 133, "133-quads133", "quad_values", "1", "v133 four-component values")
    development(fixed, agent, 137, "131-keep137", "bounded_values", "0", "v131 settings in v137")
    development(fixed, agent, 137, "137-bound137", "bounded_values", "1", "v137 compact attention")
    development(fixed, agent, 142, "131-keep142", "signed_prompt", "0", "v131 settings in v142")
    development(fixed, agent, 142, "142-signed142", "signed_prompt", "1", "v142 signed Q8 projections")
    development(fixed, agent, 143, "131-keep143", "signed_prompt", "0", "v131 settings in v143")
    development(fixed, agent, 143, "143-joint143", "signed_prompt", "1", "v143 signed Q8 with compact attention")
    development(fixed, agent, 147, "131-keep147", "eight_chunks", "0", "v131 settings in v147")
    development(fixed, agent, 147, "147-eight147", "eight_chunks", "1", "v147 eight-chunk experts")
    development(fixed, agent, 148, "147-keep148", "bounded_values", "0", "v147 settings in v148")
    development(fixed, agent, 148, "148-bound148", "bounded_values", "1", "v148 compact attention on eight chunks")
    development(fixed, agent, 149, "147-keep149", "signed_prompt", "0", "v147 settings in v149")
    development(fixed, agent, 149, "149-signed149", "signed_prompt", "1", "v149 signed Q8 on eight chunks")
    development(fixed, agent, 154, "147-keep154", "ten_chunks", "0", "v147 settings in v154")
    development(fixed, agent, 154, "154-ten154", "ten_chunks", "1", "v154 ten-chunk experts")
    development(fixed, agent, 161, "147-keep161", "stream_narrow", "0", "v147 settings in v161")
    development(fixed, agent, 161, "161-stream161", "stream_narrow", "1", "v161 streaming narrow Q8")
    development(fixed, agent, 162, "161-keep162", "ten_chunks", "0", "v161 settings in v162")
    development(fixed, agent, 162, "162-ten162", "ten_chunks", "1", "v162 ten-chunk experts with streaming")
    development(fixed, agent, 169, "161-keep169", "signed_prompt", "0", "v161 settings in v169")
    development(fixed, agent, 169, "169-signed169", "signed_prompt", "1", "v169 signed prompt with streaming verification")
    staged_development(fixed,agent)
    latest(fixed, agent)


def latest_series():
    from types import SimpleNamespace
    from isa223 import BINARY
    return SimpleNamespace(version=223,binary=BINARY)


def matched(series):
    """Pair the modern control and candidate within the four-arm qualification."""
    if getattr(series,"version",None)!=223:
        from request_pairs import starts
        yield from starts(series)
        return
    with (B/"v223-trials.csv").open(encoding="utf-8",newline="") as f:
        records = list(csv.DictReader(f))
    for name in dict.fromkeys(r["label"] for r in records):
        group = [r for r in records if r["label"]==name]
        first = group[0]
        if first["case"] not in ("cache","fixed") or first["arm"] not in ("147","223"):
            continue
        agent = first["case"]=="cache"
        assert [int(t["seed"]) for t in group]==list(range(16,20 if agent else 22))
        assert all(t["binary_sha256"]==series.binary and int(t["free"])>=640*2**20 for t in group)
        assert int(first["evaluated"])==(192574 if agent else 150000) and not int(first["cached"])
        assert all(int(r["cached"])>0 for r in group[1:])
        yield name,agent,first["arm"]=="223",group


def minimum_reply(rates):
    """Report decisions before formatting. A displayed 300.00 can still miss the floor."""
    assert len(rates)==12
    passed = sum(rate>=300 for rate in rates)
    return f"{min(rates):.6f} tok/s minimum, {passed}/12 replies at or above 300"


def restart_results(series, checkpoint):
    """Tie the restart handoff to the same paired measurements as --latest."""
    from request_pairs import stream, follow
    assert f"v{series.version}-trials.csv" in checkpoint, "Update the restart checkpoint for this comparison"
    runs = list(matched(series))
    assert len(runs)==8
    yield f"Latest matched fixed and review runs from v{series.version} by launch order. Positive seconds favor the candidate."
    for agent,case in ((False,"Fixed"),(True,"Review")):
        group = [r for r in runs if r[1]==agent]
        assert [on for _,_,on,_ in group]==[agent,not agent,not agent,agent]
        for i in (0,2):
            pair = group[i:i+2]
            (_,_,_,c),(_,_,_,t) = sorted(pair,key=lambda r:r[2])
            order = "candidate" if pair[0][2] else "control"
            prefill = (float(c[0]["prefill_ms"])-float(t[0]["prefill_ms"]))/1000
            process = float(c[0]["process_s"])-float(t[0]["process_s"])
            yield f"{case}, {order} first, saved {prefill:+.3f} s prefill and {process:+.3f} s through exit."
        for enabled,arm in enumerate(("control","candidate")):
            turns = [t for _,_,on,rows in group if on==enabled for t in rows]
            fresh = [float(r["prefill_ms"])/1000 for r in turns if not int(r["cached"])]
            assert len(fresh)==2
            if agent:
                extra = f'{follow([r for r in turns if int(r["cached"])]):.3f} tok/s on follow-ups'
            else:
                extra = minimum_reply([stream([r]) for r in turns])
            yield f"{case} {arm} averaged {mean(fresh):.3f} s prefill, {stream(turns):.3f} tok/s pooled, {extra}."


def milestone(series):
    """Compare unrounded Dec 30 timing gates. This cannot establish release eligibility."""
    from request_pairs import stream, follow
    runs = list(matched(series))
    assert len(runs)==8
    arms = []
    for enabled in (False,True):
        fixed, review = [[r for _,a,on,turns in runs if on==enabled and a==agent for r in turns]
                         for agent in (False,True)]
        assert (len(fixed),len(review))==(12,8)
        def cold(group):
            fresh = [float(r["prefill_ms"]) for r in group if int(r["cached"])==0]
            assert len(fresh)==2
            return mean(fresh)/1000
        arms.append((cold(fixed),cold(review),stream(fixed),min(stream([r]) for r in fixed),
                     stream(review),follow([r for r in review if int(r["cached"])])))
    for i,(name,target) in enumerate((("150K",118),("192K",155),("fixed",316),("slowest",300),
                                      ("review",190),("follow-ups",148))):
        control,candidate = (arm[i] for arm in arms)
        ok = candidate<=target if i<2 else candidate>=target
        if i in (2,4,5):
            ok = ok and candidate>=0.98*control
        yield name,control,candidate,target,ok


def latest(fixed, agent):
    """Keep both sides tied to the same experiment and report all misses."""
    current = latest_series()
    print("\n".join(restart_results(current,"v223-trials.csv")))
    for name,control,value,limit,ok in milestone(current):
        print(name,f"v147 {control:.6f}, v223 {value:.6f}, gate {limit}","PASS" if ok else "FAIL")
    print("For the full comparison and individual tasks run python tools/decision221.py --join")


def staged_development(fixed,agent):
    """Archived paired v220 screen."""
    from request_pairs import summarize
    from trials220 import PAIRS
    summarize(PAIRS)
    for enabled, name in enumerate(("v147 eight-chunk control", "combined prefill and staged draft")):
        labels = [label for label,is_agent,on in PAIRS.runs if not is_agent and on==enabled]
        assert labels==[labels[0], labels[0]+"b"] and labels[0].startswith("v")
        tag = labels[0][1:]
        flag = PAIRS.flags[0]
        development(fixed, agent, PAIRS.version, tag, flag[2:].replace("-", "_"),
                    str(enabled), f"v{PAIRS.version} {name}", detail=True)
    print("Dec 30 timing screen, including 98% of matched pooled and follow-up rates")
    for name,control,candidate,target,ok in milestone(PAIRS):
        print(f"{name} {control:.6f} -> {candidate:.6f} target {target}", "PASS" if ok else "FAIL")
    print("Still require independent correctness, v57 comparison and release checks.")
    from live201 import STAGES, check as check_phase
    from report201 import paired
    reviews = check_phase(STAGES,verbose=False)
    print("Separate v201 agent-only comparison, two clean starts per policy.")
    for arm,values in paired(reviews):
        print(f"{arm} prefill {values['prefill']:.3f} s, stream {values['rate']:.3f} tok/s, "
              f"follow-ups {values['follow_rate']:.3f} tok/s, wall {values['wall']:.3f} s.")
    from fixed201 import check as fixed_check
    fixed_check()
    print("Development comparison only. Require repeatable matched gains, exact validation,"
          " fresh v57 transfer controls and unseen tasks before promotion.")


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["--latest"], ["--restart"]):
        raise SystemExit("Run python tools/goal_budget.py [--latest | --restart] with assertions enabled.")
    if sys.argv[1:]==["--restart"]:
        # The durable objective and the changing experiment checkpoint live together.
        text = (B.parent / "docs" / "PERFORMANCE_GOAL.md").read_text(encoding="utf-8")
        objective, checkpoint = text.split("## Resume here\n", 1)
        objective = objective.split("## Restart objective\n", 1)[1].strip()
        next_step, marker, _ = checkpoint.partition("Print the reusable objective")
        next_step = next_step.strip()
        assert objective and marker and next_step.startswith("**Next action on restart.**")
        sys.stdout.reconfigure(encoding="utf-8")
        results = "\n".join(restart_results(latest_series(), next_step))
        print(objective, next_step, results, sep="\n\n")
    else:
        main(latest_only=bool(sys.argv[1:]))
