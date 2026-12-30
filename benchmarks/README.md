# Benchmark guide

[Overview](../README.md) · [Profiling and experiments](../docs/PERFORMANCE.md) · [Engine internals](../docs/ARCHITECTURE.md)

For the [v221 independent study](../docs/QUALIFICATION.md), run `python tools/decision221.py`. The [v220 native arguments](v220-args.json) include the fixed prompt. The [agent arguments](v220-agent.args) supply one option or value per line for `tools/agent15.py`. The frozen histories require local archives. Use unique labels and never substitute a generated history for a frozen replay.

[v222 tail reuse](../docs/TAIL_SWEEP.md) includes a [fixed argument file](v222-args.json), [agent options](v222-agent.args), all measurements and one failed timing gate. Run `python tools/decision221.py --tail` and `python tools/tail222.py` for independent checks.

## Dynamic 3.5 Q5 and tool diagnostics

See the [research decisions and reproduction guide](../docs/DYNAMIC35_GOAL.md) for the [paired Q5_K_M runs](v250-starts.csv), [independent tool experiment](v251-mail.csv), [Q5_K_S screen](v254-starts.csv) and [remaining time gaps](v254-gaps.csv). Constrained and unrestricted answers are scored separately. All are research checkpoints.

## v231 Historical versus Dynamic 3.5 payload audit

[Tensor-level SHA256 inventory](v231-payloads.csv) compares the two Q4 first shards after whole-file validation. [Interpretation](../docs/DYNAMIC35_GOAL.md) distinguishes a format change from a payload change.

## v230 Independent opening tokenizer check

[Objective and setup](../docs/DYNAMIC35_GOAL.md) · [b12973 binaries](v230-reference.csv) · [all history boundaries](v230-tokens.csv). The full review opening matches token for token.

## v229 Exact-width Dynamic 3.5 verifier

[Analysis and reproduction](../docs/DYNAMIC35.md) · [starts](v229-starts.csv) · [fixed replies](v229-turns.csv) · [review turns](v229-review.csv) · [resources](v229-resources.csv). The fixed generation gain reproduced in both orders. Wall time did not.

## v228 Q8 verifier profile

See the [projection study](../docs/DYNAMIC35.md), [Nsight Systems launches](v228-head.csv) and [exact-logit replays](v228-replay.csv). Timings are diagnostic only.

## v226–227 PLE storage

[Setup, limits and decisions](../docs/DYNAMIC35.md) accompany the [v226 CPU replays](v226-host.csv), [v227 alternative](v227-host.csv), [application starts](v226-app.csv), [lookup and process counters](v226-phases.csv) and [replies](v226-turns.csv). Keep the baseline mapping. SSD here means explicit unbuffered reads with a bounded row cache.

## v225 Dynamic 3.5 Q4 probe

See the [opt-in build and limits](../docs/DYNAMIC35.md), [residency model](v225-residency.csv), [fixed outputs and timing digests](v225-fixed.csv) and [coding review](v225-review.csv). Changed weights require fresh features. Keep v223 available for the original target.

## v224 Dynamic 3.5 directory probe

See [the compatibility study](../docs/DYNAMIC35.md) and [ten shard records](v224-layout.csv).
Run `python tools/layout224.py` offline to summarize the checked-in data.

## v223 long-context benchmark

Use the [build instructions](../README.md#compile) and [original weights](#model-files). Install the matching DFlash2 file as well as both GGUF shards. Use an idle GPU with at least 23,000 MiB free on the reference machine. Run from a VS Developer PowerShell 7.4+ with Python assertions enabled. Use separate labels for every run. The following is an opt-in standalone benchmark with the historical sampler.

```powershell
cmake --build build --parallel 2 --target spec150 draft_stage
if ($LASTEXITCODE) { throw "Build failed" }
.\build\draft_stage.exe
if ($LASTEXITCODE) { throw "Draft parity failed" }
nvidia-smi
$options = @(Get-Content benchmarks/v223-args.json -Raw | ConvertFrom-Json)
$trial = "joined-" + (Get-Date -Format yyyyMMdd-HHmmss)
$dest = New-Item -ItemType Directory -Path "results/$trial"
& .\build\spec150.exe @options 1> "$dest/fixed.txt" 2> "$dest/fixed.log"
if ($LASTEXITCODE) { throw "Fixed failed" }
Select-String -Path "$dest/fixed.log" -Pattern '^prefill_ms=|^run=|^sweep_tail '
```

The [fixed argument file](v223-args.json) includes the prompt. Keep it unchanged for each fresh process. For the direct control omit only `--join-draft`. The [agent argument file](v223-agent.args) is for the Python harness. It uses one argument per line. A new investigation uses current sources, so token counts, tool feedback and task outcomes can differ from the frozen evaluation.

```powershell
$opts = @(Get-Content benchmarks/v223-agent.args)
$label = "review-" + (Get-Date -Format yyyyMMdd-HHmmss)
python tools/agent15.py batch $label --candidate build/spec150.exe @opts
if ($LASTEXITCODE) { throw "Session failed" }
Get-Content "results/$label/turns.csv"
```

Use `mail` for the email defect investigation. Both use installed Python library sources. The historical environment used Python 3.14. Keep the 150K long-KV lower limit and all upper context and free-memory checks. For subsequent runs of the same investigation, supply `--history $label` with a new destination label. To inspect the published data without weights, run `python tools/decision221.py --join`, `python tools/producers223.py` and `python tools/join223.py`. See [methods, comparisons and limits](../docs/JOINED_DRAFT.md).

## Inspect the saved measurements without a GPU

[Fixed prompt](coding150k.csv) has 300 rows across twenty-five configurations. [Sessions](sessions.csv) has 108 turns across twenty-six runs. Each fixed row records the seed, occupied and cached input, prefill and first-token times, visible count, stop state, duration and SHA-256 of the token IDs. Times with an `_ms` suffix use milliseconds. `free` is reported device memory in bytes. Empty fields were unavailable or inapplicable.

Run this Python snippet at the repository root with the standard library. It recalculates throughput from durations and checks the reported output fingerprints against the baseline. It needs no CUDA installation.

```python
import csv
from pathlib import Path

with Path("benchmarks/coding150k.csv").open() as f:
    rows = list(csv.DictReader(f))
baseline = {}
for build in ("v4-slim", "v30", "v32", "v33", "v37", "v38", "v39", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v48", "v49", "v50", "v51", "v52", "v53", "v54", "v55", "v56", "v57"):
    group = [r for r in rows if r["build"] == build]
    assert len(group) == 12
    assert {(r["start"], int(r["seed"])) for r in group} == {
        (start, seed) for start in "AB" for seed in range(16, 22)
    }
    assert sum(int(r["cached"]) == 0 for r in group) == 2
    for r in group:
        assert r["prompt_tokens"] == "150000" and r["eos"] == "1"
        sig = (r["visible"], r["output_ids_sha256"])
        assert baseline.setdefault(r["seed"], sig) == sig
    intervals = sum(int(r["visible"]) - 1 for r in group)
    seconds = sum(float(r["stream_ms"]) for r in group) / 1000
    assert intervals == 4250
    print(build, round(intervals / seconds, 3), "tok/s")
```

The stored fingerprints allow comparisons of the records. Independent byte verification requires the original or newly generated outputs. For ID fingerprints, join decimal token IDs with single ASCII spaces and hash the result without a trailing newline. [Process metadata](recordings.json) gives the complete stdout, prompt and binary hashes. Each pair lists the first start before the second.

Use `python tools/reply55.py` to check [266 rounds](v55-reply.csv) across two [full Nsight Systems captures](../docs/WARM_REPLY.md) of seed 17. The [proposal table study](../docs/DRAFT_COVERAGE.md) compares four orderings on the [saved 150K prefix](v55-rows.csv). Run `python tools/rows55.py` for the unprofiled results.

Run `python tools/check57.py` with NumPy to recompute the [v57 fresh rates](../docs/PACKED_ACTIVATIONS.md#two-fresh-starts) from [token intervals](v57-pacing.csv). It verifies the full prompt hash, visible ID hashes, rendered bytes, EOS, cache boundaries, binary identity and exact flag changes. Compare the [prefill segments](v57-prefill.csv), [time per round](v57-cost.txt), [CPU, GPU and PCIe samples](v57-host.txt) and [width totals](v57-fixed-widths.csv). Use `python tools/width48.py --v57` to check [each seed](v57-seed-widths.csv) against its time budget.

`python tools/trace57.py` reads the separate [restored runs](v57-restored.csv) and [four full seed 17 captures](v57-reply.csv). The [kernel study](../docs/PACKED_ACTIVATIONS.md#nsight-systems) describes the matched switch settings, synthetic CUDA test and profiling overhead.

Use `python tools/prices56.py` with NumPy to check the [v56 replay estimates](v56-prices.csv) against [eight restored runs](v56-saved.csv). The [batch size study](../docs/BATCH_COSTS.md) compares all four schedules in both orders.

The [v55 residual projection replay](../docs/BRANCH_PAIRS.md) covers all 78 post-injection matrices. Run `python tools/branches55.py` to check the [timing samples](v55-branches.csv) and [Nsight Compute counters](v55-counters.csv).

The [page allocation study](../docs/PAGE_BUDGET.md) compares [expert placement](v54-placement.csv), [uniform page counts](v54-budget.csv) and [four restored runs](v54-saved.csv). Run `python tools/placement54.py`, `python tools/budget54.py` and `python tools/check54.py` with NumPy. The [GPU checks](v54-fifo-test.txt) cover each FIFO size and long suffix relocation.

Use `python tools/warm54.py` with NumPy to pair the [518 round counts](v54-requests.csv) with the visible gaps in both fresh starts. The [warm comparison](../docs/PAGE_BUDGET.md#where-the-warm-replies-saved-time) separates changes in requested bytes from changes in elapsed time.

Use `python tools/critical54.py` for the [Nsight Systems measurements](v54-fill.csv) of the interval from KV lookup to attention across [four rounds](../docs/PAGE_BUDGET.md#gpu-timeline).

The [finer price comparison](../docs/BATCH_COSTS.md#sensitivity-to-smaller-price-changes) includes [estimates](v56-sensitivity.csv), [24 measured replies](v56-pairs.csv) and [decision differences](v56-confidence.csv). Run `python tools/sensitivity56.py` and `python tools/confidence56.py` with NumPy.

Run `python tools/trace56.py` to compare the [four Nsight Systems captures](v56-reply.csv) of seed 17. The [trace analysis](../docs/BATCH_COSTS.md#nsight-systems-comparison) separates graph submission and GPU kernel time.

For the [v56 fresh runs](../docs/BATCH_COSTS.md#two-fresh-starts), run `python tools/check56.py` and `python tools/width48.py --v56` with NumPy. See [time by seed](v56-seed-widths.csv), [batch sizes](v56-fixed-widths.csv), [phase costs](v56-cost.txt), [prefill](v56-prefill.csv) and [hardware samples](v56-host.txt).

For the [v55 fresh runs](../docs/DRAFT_COVERAGE.md#two-fresh-starts), run `python tools/width48.py --v55`. See [verification time by seed](v55-seed-widths.csv), [batch sizes](v55-fixed-widths.csv), [phase costs](v55-cost.txt), [prefill](v55-prefill.csv) and [memory and PCIe samples](v55-host.txt).

For the [fresh 150K split page trial](../docs/PAGE_BUDGET.md#two-fresh-150k-starts), run `python tools/width48.py --v54` and inspect [time per seed](v54-seed-widths.csv), [widths](v54-fixed-widths.csv), [phase costs](v54-cost.txt), [prefill](v54-prefill.csv) and [memory and PCIe samples](v54-host.txt).

Run `python tools/gate54.py` and `python tools/trace54.py` to compare [packed down inputs](v54-packed.csv), [smaller row groups](v54-lean.csv) and [Q6_K counters](v54-counters.csv). The [down projection study](../docs/DOWN_INPUTS.md) explains the difference between an isolated layer and the weighted schedule.

Run `python tools/gate53.py` for the [one to three position](v53-short.csv), [packed input](v53-input.csv) and [explicit vector load](v53-vector.csv) expert replays. Run `python tools/trace53.py` for the [Nsight Systems](v53-nodes.csv) and [Compute](v53-counters.csv) checks. The [gate study](../docs/SHORT_GATES.md) separates kernel timings from complete requests. Run `python tools/critical53.py` for [four integrated graph captures](v53-critical.csv), including input packing, overlap with the cold gate and the delay before the down projection.

Run `python tools/check53.py` to compare the [short](v53-saved.csv) and [combined](v53-combined.csv) changes, including [restored verification times](v53-restored-widths.csv). For the [full fresh trial](../docs/SHORT_GATES.md#two-empty-cache-starts), run `python tools/width48.py --v53` and inspect [time per seed](v53-seed-widths.csv), [widths](v53-fixed-widths.csv), [phase costs](v53-cost.txt), [prefill](v53-prefill.csv) and [memory and PCIe samples](v53-host.txt).

The [v52 setup study](../docs/GRAPH_SETUP.md) includes [restored timings](v52-saved.csv), [time to each token milestone](v52-latency.csv) and the [fresh trial](v52-fresh.csv). Recalculate with `python tools/check52.py` and `python tools/width48.py --v52`. Inspect [host samples](v52-host.txt), [phase costs](v52-cost.txt), [widths](v52-fixed-widths.csv) and [prompt processing](v52-prefill.csv) separately.

The [v51 direct journal study](../docs/DIRECT_JOURNAL.md) compares [restored prefixes](v51-saved.csv), [Nsight Systems intervals](v51-trace.csv), [Nsight Compute counters](v51-ncu.txt) and [rollback tests](v51-rollback.txt). Run `python tools/check51.py`, `python tools/trace51.py` and `python tools/width48.py --v51` for offline summaries. The [prefill log](v51-prefill.csv), [host samples](v51-host.txt), [width counts](v51-fixed-widths.csv) and [round costs](v51-cost.txt) describe the separate two-start trial.

The [v50 replay study](../docs/QUEUED_REPLAY.md) includes [restored comparisons](v50-saved.csv), [Nsight timing](v50-overlap.csv), [fresh prefill](v50-prefill.csv), [host samples](v50-host.txt) and [phase costs](v50-cost.txt). Use `python tools/check50.py`, `python tools/trace50.py` and `python tools/width48.py --v50` to audit the checked-in data. With NumPy, use `python tools/demand50.py` to compare [expert requests and visible pauses](v50-demand.csv) and [eviction policies](v50-eviction.csv). Run `python tools/gate50.py` for the separate [gate comparison](v50-scale.csv).

Run `python tools/anchors49.py` to compare the [two proposal audits](v49-anchors.csv) or `python tools/trace49.py` to check [profile totals](v49-trace.csv) and [clock samples](v49-clocks.csv).

The [v49 schedule](../docs/VERIFY_COSTS.md) includes the [offline replay](v49-replay.csv), [actual batch counts](v49-observed.csv), [saved runs](v49-saved.csv), [fresh costs](v49-cost.txt), [prefill segments](v49-prefill.csv), [width counts](v49-fixed-widths.csv) and [telemetry](v49-host.txt). Run `python tools/policy49.py`, `python tools/check49.py`, `python tools/check49.py budget` and `python tools/width48.py --v49` at the repository root. The last command audits the [time available at each width](v49-seed-widths.csv).

The [v48 fresh comparison](../docs/MIX_ROWS.md#two-fresh-starts) records [width counts](v48-fixed-widths.csv), [prefill segments](v48-prefill.csv), [round costs](v48-cost.txt) and [hardware samples](v48-host.txt). Run `python tools/check48.py budget` to verify the workload and inspect each seed. Run `python tools/width48.py` for the [time needed by width](../docs/MIX_ROWS.md#where-verification-needs-to-get-faster) using the [per-seed records](v48-seed-widths.csv).

The [residual gate study](../docs/MIX_ROWS.md) includes [matrix timings](v48-mix.csv), [restored-prefix runs](v48-saved.csv), [Nsight kernel totals](v48-trace.csv) and [320 layer timelines](v48-layers.csv). Run `python tools/check48.py screen`, `python tools/check48.py`, `python tools/trace48.py` and `python tools/overlap48.py` to verify these records. Each timeline starts at the layer's expert lookup and uses nanoseconds. Both cold-kernel timestamps are zero when that kernel is absent.

The [v47 PLE experiment](../docs/PLE_ROWS.md) includes [isolated projections](v47-ple.csv), [saved-prefix streams](v47-saved.csv), [fresh widths](v47-fixed-widths.csv), [prefill segments](v47-prefill.csv), [round costs](v47-cost.txt) and [hardware samples](v47-host.txt). Run `python tools/check47.py screen`, `python tools/check47.py` and `python tools/check47.py budget` from the repository root.

The [v46 state and prefill study](../docs/STATE_BANKS.md) includes [saved-prefix streams](v46-saved.csv), [fresh widths](v46-fixed-widths.csv), [prompt segments](v46-prefill.csv), [storage layouts](v46-sweeps.csv), [round costs](v46-cost.txt) and [hardware readings](v46-host.txt). Run `python tools/check46.py`, `python tools/check46.py budget` and `python tools/sweep46.py` to verify these records without a GPU. Count repeated transfer totals once per process.

The [v49 width breakdown](v49-session-widths.csv) covers both fixed starts and two [four-turn investigations](../docs/VERIFY_COSTS.md#four-turn-coding-investigation). The session label `agent48-cache-linear` identifies the v49 schedule on the v48 executable.

The [v48 width breakdown](v48-session-widths.csv) compares both fixed starts with the v47 and v48 replays of the [74-file investigation](../docs/MIX_ROWS.md#four-turn-coding-investigation).

The [v47 width breakdown](v47-session-widths.csv) covers the new starts and the [v46 and v47 investigation](../docs/PLE_ROWS.md#four-turn-coding-investigation). The [v46 width breakdown](v46-session-widths.csv) compares the two new starts and the same [four-turn investigation](../docs/STATE_BANKS.md#four-turn-coding-investigation) on v45 and v46. The [v45 width breakdown](v45-session-widths.csv) includes both fresh starts and the [four-turn investigation](../docs/SOURCE_RANKS.md#four-turn-coding-investigation) on v44 and v45. The [v44 width breakdown](v44-session-widths.csv) compares both fresh starts and the four-turn runs on v43 and v44. The [v43 width breakdown](v43-session-widths.csv) covers the two fresh starts and both v42 and v43 replays of the same 74-file history. The [v42 width breakdown](v42-session-widths.csv) compares verification costs on the v42 fixed runs and the same agent history on v41 and v42. The [v40 width breakdown](v40-session-widths.csv) includes the new fixed runs and compares the same four-turn investigation on v39 and v40. The [prior breakdown](v39-session-widths.csv) compares both v39 fixed starts with the four-turn cache investigations on v33 and v39. Sum the verification milliseconds for widths 4, 6 and 8 and divide by all verification milliseconds for each workload to measure how much time the wide gate can affect. The table excludes known input processing.

### Compare delivery within a reply

Run `python tools/pace_report.py --v57` to compare [v56](v56-pacing.csv) with [v57](v57-pacing.csv) in `results/v57-pacing.html`. Select either 150K start or a turn of the 74-file investigation. [Time by width](v57-session-widths.csv) covers both workloads.

Run `python tools/pace_report.py --v56` to build `results/v56-pacing.html` from [v55](v55-pacing.csv) and [v56](v56-pacing.csv). The [batch sizes](v56-session-widths.csv) include both fixed runs and both configurations of the [four-turn investigation](../docs/BATCH_COSTS.md#four-turn-agent-session).

Run `python tools/pace_report.py --v55` to build `results/v55-pacing.html` from [v54](v54-pacing.csv) and [v55](v55-pacing.csv). The [batch sizes](v55-session-widths.csv) include both fixed runs and both configurations of the [four-turn investigation](../docs/DRAFT_COVERAGE.md#four-turn-agent-session).

Run `python tools/pace_report.py --v54` to build `results/v54-pacing.html` from [v53](v53-pacing.csv) and [v54](v54-pacing.csv). Compare the [verification batch sizes](v54-session-widths.csv) for both fresh starts and the [four-turn session](../docs/PAGE_BUDGET.md#four-turn-agent-session).

Run `python tools/pace_report.py --v53` to build `results/v53-pacing.html` from [v52](v52-pacing.csv) and [v53](v53-pacing.csv). See the [fixed and agent batch sizes](v53-session-widths.csv) and use `python tools/warm52.py --v53` with NumPy to compare [848 matched warm rounds](../docs/SHORT_GATES.md#where-warm-replies-saved-time) by width and expert misses.

Run `python tools/pace_report.py --v52` to build `results/v52-pacing.html` from [v51](v51-pacing.csv) and [v52](v52-pacing.csv). The [width counts](v52-session-widths.csv) compare the fixed study with a four-turn investigation. See the [graph setup study](../docs/GRAPH_SETUP.md) for the time to first token, completion times and Nsight traces.

Run `python tools/warm52.py` with NumPy to compare [94 opening-reply graph timings](v52-rounds.csv) with a separate analysis of warm delivery gaps. The [method and limits](../docs/GRAPH_SETUP.md#expert-transfers-on-the-slowest-reply) explain how the check matches v50 routing to v52 output.

Use `python tools/pace_report.py --v51` to build `results/v51-pacing.html` from [v50](v50-pacing.csv) and [v51](v51-pacing.csv). Select any fixed reply or turn of the coding investigation. The [width counts](v51-session-widths.csv) show how often each path ran. Run `python tools/first51.py` to compare [first uses](v51-first.csv) with later gaps and inspect the separate [graph construction measurements](v51-construction.csv).

Use `python tools/pace_report.py --v50` to build `results/v50-pacing.html`. It compares [v49](v49-pacing.csv) with [v50](v50-pacing.csv) on the twelve fixed replies and four turns of the same 74-file investigation. The [session width counts](v50-session-widths.csv) cover both fixed starts and the two agent configurations.

Use `python tools/pace_report.py --v49` to generate `results/v49-pacing.html` from the v48 and [v49 intervals](v49-pacing.csv). Run `python tools/pacing49.py` for a text comparison of v48 and v49.

Run `python tools/pace_report.py --v48` and open `results/v48-pacing.html` to compare v47 and v48 for all 16 replies. The [v48 intervals](v48-pacing.csv) use the same format as v47. Run `python tools/pacing48.py` for the text audit.

Run `python tools/pace_report.py` from the repository root and open `results/v47-pacing.html`. The self-contained page compares v46 and v47 at each fixed seed and on each of the four agent turns. It needs no GPU, model files or server. Run `python tools/pacing47.py` for the text summary alone.

The [interval table](v47-pacing.csv) stores differences between consecutive visible timestamps in units of 100 nanoseconds. The first-token wait is separate. Each row corresponds to one reply. The script checks interval counts, durations and rates against the fixed and agent records before plotting. A rolling window spans 64 intervals between 65 token timestamps. Adjacent windows share 63 intervals. Use them to inspect pacing within a reply. They are statistically dependent.

### Reading the tables

For the agent sessions use `sum(visible - 1) / sum((last_ms - ttft_ms) / 1000)` within a session. The `process_s` and `prefill_s` fields appear only on turn zero. `input` is occupied context before generation, `occupied` is measured after the reply. The `passed` flag records the particular turn check. Some checks only look for key details in the answer. See [task outcomes](../README.md#coding-sessions-with-tool-feedback).

The [v34 route capture](v34-turns.csv) is a separate diagnostic. Compare its output hashes with `agent33-reduce` in [sessions.csv](sessions.csv). The [per-turn traffic](v34-traffic.csv) includes a total row for each policy. See the [replay and live experiment](../docs/EXPERT_AGING.md) for the distinction between requested payload and measured latency.

The [three-position study](../docs/THREE_POSITIONS.md) includes [individual kernel samples](v38-samples.csv), [route accounting](v38-screen.txt), [saved-prefix tests](v38-saved.txt), [verification times by batch width](v38-widths.csv), [per-round cost](v38-cost.txt) and [host and GPU readings](v38-host.txt). The width table lists four saved-prefix processes followed by the paired fresh starts for v37 and v38. Each row aggregates six responses. Phase counters include terminal EOS work, so use the visible intervals in [coding150k.csv](coding150k.csv) for generation speed.

The [wide-gate study](../docs/SHIFT_GATE.md) compares [shifted products](v39-gates.csv) and [byte selection](v39-perm-gates.csv) alongside a [forced-width Systems trace](v39-capture.txt), [prompt lookup estimates](v39-lookup.txt), [width selection estimates](v39-policy.txt), [saved-prefix runs](v39-saved.txt) and [width costs](v39-widths.csv). The [round costs](v39-cost.txt) and [hardware samples](v39-host.txt) describe the unprofiled v39 runs. Use `python tools/check39.py` to recompute kernel timings from the published medians.

The [tiled vocabulary study](../docs/TILED_HEAD.md) includes [saved-prefix comparisons](v40-saved.txt), [verification times by width](v40-widths.csv), [fresh prefill segments](v40-prefill.csv), [round costs](v40-cost.txt) and [hardware readings](v40-host.txt). Use `python tools/check40.py` to check the isolated samples and `python tools/check40.py timing` to compare verification times. The scheduled sweep bytes count the uploads recorded by the engine. The GPU TX and RX samples cover the whole device.

For the fixed v45 run, see the [verification widths](v45-fixed-widths.csv), [prefill segments](v45-prefill.csv), [hardware samples](v45-host.txt) and [round costs](v45-cost.txt). Run `python tools/budget45.py` to recompute per-seed budgets. Each segment row repeats the per-process sweep and request totals. Count those totals once per start.

The [v45 draft study](../docs/SOURCE_RANKS.md) includes [14 restored-prefix processes](v45-saved.csv) and the [source vocabulary](python314.ids). Run `python tools/check45.py` for the saved-prefix comparison and `python tools/gate45.py` for the [paired-warp experiment](../docs/PAIRED_WARPS.md). Both checks use the Python standard library and the checked-in data.

The [v44 transfer experiment](../docs/COLD_GATES.md) compares [CUDA graph timings](v44-gate.csv), [request frequencies](v44-demand.csv), [Nsight Systems traces](v44-traces.txt) and [Nsight Compute counters](v44-counters.txt). The saved-prefix [streams](v44-streams.csv), [per-width timings](v44-widths.csv) and [audit](v44-saved.txt) use the full draft vocabulary. Recompute the summaries with `python tools/check44.py`, `python tools/check44.py screen` and `python tools/demand44.py`.

For v44, see [token gaps](v44-gaps.csv), [fresh verification widths](v44-fixed-widths.csv), [prompt segments](v44-prefill.csv), [round costs](v44-cost.txt) and [hardware samples](v44-host.txt). Run `python tools/check44.py fixed-timing` and `python tools/budget44.py` to check generation time and estimate how much time expert transfers could account for.

The [v43 Nsight Systems traces](v43-trace.txt) show which fill kernels overlap other GPU work. The [expert retention replay](v43-recent.csv) estimates requested bytes for nine eviction windows. Run `python tools/recent43.py` to compare them with recorded misses and traffic without local weights or route logs.

The [v42 expert replay](v42-reuse.csv) compares recent use and long-term frequency under the same protected slots. Run `python tools/check42.py traffic` for an offline check. The [Nsight Systems summary](v42-trace.txt) shows the two forced-width profiles.

The [v43 router and expert study](../docs/EXPERT_PANELS.md) includes [timings by kernel](v43-panels.csv), [Nsight Compute counters](v43-counters.txt), [opcode comparisons](v43-sass.txt), [saved-prefix runs](v43-saved.txt), [verification widths](v43-widths.csv), [prefill](v43-prefill.csv), [round costs](v43-cost.txt) and [hardware samples](v43-host.txt). Run `python tools/check43.py` and `python tools/check43.py timing` to check the timing tables without a GPU.

The [QSA index experiment](../docs/INDEX_PANEL.md) includes [microbenchmarks](v42-index.csv), [Nsight counters](v42-counters.txt), [saved-prefix results](v42-saved.txt), [verification widths](v42-widths.csv), [prefill segments](v42-prefill.csv), [round costs](v42-cost.txt) and [hardware samples](v42-host.txt). Use `python tools/check42.py` and `python tools/check42.py timing` to inspect both the isolated and integrated results without a GPU.

The [Q8 projection experiment](../docs/Q8_ROWS.md) includes [timing medians](v41-matrices.csv), [saved-prefix tests](v41-saved.txt), [verification widths](v41-widths.csv), [prefill segments](v41-prefill.csv), [round costs](v41-cost.txt) and [hardware samples](v41-host.txt). Run `python tools/check41.py` to check the projection data and `python tools/check41.py timing` for the integrated comparison. These two commands use only published data.
## v151 through v153 routed product experiments

[Wider Q6_K down](../docs/EIGHT_CHUNKS.md#v151-testing-a-wider-q6_k-down-projection) · [Ten chunks](../docs/TEN_CHUNKS.md) · [Full reproduction context](#v145-and-v146-larger-expert-windows)

Run the following checks from the repository root with Python assertions enabled. These commands use published aggregates and do not launch inference.

```powershell
python tools/route147.py
python tools/strip151.py
python tools/window152.py
python tools/strip153.py
```

To reproduce the probes, configure a clean Release build for SM 86. Build the `quad_down`, `ten_window` and `verify` targets. Run the host planner test with `ctest --test-dir build -R '^verify$' --output-on-failure`. The GPU probes need the local weights and the private `results/v64-route.bin` matching [v147](v147-checks.csv). The v152 export reads the identical route record from `profiles/v143-session.bin`. Keep the 23,000 MiB initial headroom check. Use an idle GPU and unique paths for all new recordings.

| Version | Original probe | Seeds | Memcheck and profile arguments | Capture layers |
| --- | --- | --- | --- | --- |
| 151 | `build/quad151/quad_down.exe` | 151, 152 | `151 4`, `151 5` | 16, 25 |
| 153 | `build/ten153/ten_window.exe` | 153, 154 | `153 4`, `153 5` | 2, 25 |

Use the [v146 recording protocol](#v145-and-v146-larger-expert-windows) with the corresponding version, paths and arguments from this table. Run Compute Sanitizer memcheck first. Run each timing seed in its own process with no profiler. Then run Nsight Compute on both captures with the original metrics, default protections and no clock changes. Preserve the executable hash, original arguments, unfiltered events, stderr, reports and raw counter CSV files. The `export` argument to each script requires the original files and paths. Both CUDA scripts check binary fingerprints against the recorded version. Use new labels and hashes for a fresh build. Never substitute these timing events for request benchmarks.

[Q6_K events](v151-strip.csv) · [Q6_K counters](v151-compute.csv) · [Route counts](v152-groups.csv) · [Model](v152-cost.csv) · [Eight versus ten events](v153-strip.csv) · [Eight versus ten counters](v153-compute.csv)

## v150 offline width costs

[Method](../docs/AGENT_ROUNDS.md#v150-what-can-width-selection-save) · [Turn aggregates](v150-frontier.csv) · [Width prices](v149-rounds.csv)

Run `python tools/frontier150.py` to check all 40 turn aggregates against the paired records. Run `python tests/frontier150_case.py` to compare the recurrence with exhaustive enumeration and test rejection of invalid traces. Neither command runs the engine. Recomputing with `python tools/frontier150.py export` additionally requires the private v149 session draw audit, its v147 source log, and the v62 fixed draw audit and log. Keep these files local. Never use hindsight choices for dispatch or claim the estimated times as measured generation.

## v149 signed Q8 on eight-chunk windows

[Analysis](../docs/SIGNED_PROMPT.md#v149-signed-q8-on-eight-chunks) · [Paired requests](v149-trials.csv) · [Executable and audit hashes](v149-checks.csv) · [Thermal samples](v149-clocks.csv)

Use the published CSV files with assertions enabled. The PowerShell command without a step lists existing labels. All eight original starts are complete.

```powershell
python tools/session149.py
python tools/phase142.py 149
python tools/projections149.py
python tools/trials149.py
python tools/request_pairs.py 149
python tools/sweep121.py 149
python tools/variation142.py 149
.\tools\paired99.ps1 -Version 149
```

Both arms use the hashed v147 verifier. The treatment adds `--signed-prompt` after `--eight-chunks`. Retain all other controls including the [v147 launch settings](../tools/trials147.py). The profile needs the original v147 review, draw, route and Systems files. Run `python tools/session149.py capture` and then `python tools/session149.py export` and `python tools/phase142.py 149 export` in the original capture layout with an idle GPU. Follow [the v147 protocol](#v147-mixed-expert-windows) with version 149 and [the v149 pair order](../tools/trials149.py). Retain all old runs. Use unused labels for new starts, run one step at a time and stop on any identity or output mismatch. Only use `python tools/trials149.py export` after validating all eight raw starts. The comparison includes distinct cold launches even on the same executable.

## v148 compact attention on eight-chunk windows

[Analysis](../docs/COMPACT_ATTENTION.md#v148-compact-attention-with-eight-chunk-routing) · [Paired requests](v148-trials.csv) · [Executable and audit hashes](v148-checks.csv) · [Thermal samples](v148-clocks.csv)

Use the published CSV files with assertions enabled. The PowerShell command without a step lists existing labels. All eight original starts are complete.

```powershell
python tools/session148.py
python tools/interaction148.py
python tools/trials148.py
python tools/request_pairs.py 148
python tools/sweep121.py 148
python tools/variation142.py 148
.\tools\paired99.ps1 -Version 148
```

Both arms use the hashed v147 verifier. The treatment adds `--bounded-values --prompt-filter` after `--eight-chunks`. Retain all other controls including the [v147 launch settings](../tools/trials147.py). The profile needs the original v147 review, draw, route and Systems files. Run `python tools/session148.py capture` and then `python tools/session148.py export` in the original capture layout with an idle GPU. Follow [the v147 protocol](#v147-mixed-expert-windows) with version 148 and [the v148 pair order](../tools/trials148.py). Retain all old runs. Use unused labels for new starts, run one step at a time and stop on any identity or output mismatch. Only use `python tools/trials148.py export` after validating all eight raw starts. The comparison includes distinct cold launches even on the same executable.

## v147 mixed expert windows

[Experiment](../docs/EIGHT_CHUNKS.md#v147-integration) · [Instructions](v147-instructions.csv) · [Identity](v147-checks.csv) · [Sweeps](v147-sweeps.csv) · [Timeline](v147-timeline.csv) · [Control](v147-control.csv) · [Candidate](v147-stages.csv)

Check the published evidence offline with assertions enabled. The last command only lists the eight original labels and checks for existing results.

```powershell
python tools/isa147.py
python tools/sweep147.py
python tools/session147.py
python tools/route147.py
python tools/window_cost147.py
python tools/trials147.py
python tools/request_pairs.py 147
python tools/sweep121.py 147
python tools/variation142.py 147
python tests/sweep_intervals.py
.\tools\paired99.ps1 -Version 147
```

For original capture, build SM 86 Release targets `spec150` and `eight_window` under `build/eight147`. Use the v146 route hash and isolated memcheck procedure with seed 147 and both formats. Check the exact executable hash in [isa147.py](../tools/isa147.py) before `python tools/isa147.py export`. Use the frozen v131 review and private v131 Systems database. With the GPU idle and the [resource checks](../docs/PERFORMANCE_GOAL.md#correctness-safety-and-publication) satisfied, run `python tools/session147.py capture` once, then `python tools/session147.py export` and `python tools/route147.py export`. Preserve the original trace and use new labels for repeats. Compare equal total positions across all sweeps because the second boundary shifts by 512 tokens.

**All eight starts are complete.** [Measured requests](../docs/EIGHT_CHUNKS.md#matched-requests) · [Every reply](v147-trials.csv) · [Launch order](v147-attempts.csv) · [Settings](v147-settings.csv). Do not overwrite the original runs. For regeneration use the [v147 order](../tools/trials147.py) with one process at a time. Check existing labels before starting. Validate any completed step using `python tools/trials147.py LABEL` and preserve incomplete attempts. Run `.\tools\paired99.ps1 -Version 147 -Step N` for each unused step in order from 1 to 8. Stop on any mismatch. Only after all eight pass, run `python tools/trials147.py export`, `python tools/request_pairs.py 147` and `python tools/sweep121.py 147`. Report the fixed minimum, both orders of both workloads and the cost through process exit.

## v145 and v146 larger expert windows

[Analysis](../docs/EIGHT_CHUNKS.md) · [Replay](../tools/window145.py) · [Probe](../src/eight_window.cuh) · [Matched CUDA events](v146-strip.csv) · [Compute counters](v146-compute.csv)

Run `python tools/window145.py` and `python tools/strip146.py` offline with assertions enabled. For exact regeneration, preserve the original paths below and use separate labels for subsequent experiments.

1. Use the private v143 routing record and Nsight Systems database with `python tools/window145.py export`. Check the seven costs against [the full six-chunk stages](v145-stages.csv) and [the grouped counts](v145-groups.csv). The projection estimates assume cost proportional to live tiles.
2. For the original probe use revision `6cbf8ac`. Configure `build/eight146` as SM 86 Release and build `spec150` and `eight_window`. Check the SHA-256 values in [strip146.py](../tools/strip146.py) before using the original export. Verify `results/v64-route.bin` against the route hash in [v143 checks](v143-checks.csv). Keep other GPU processes stopped.
3. For B equal to 4 then 5, run `compute-sanitizer --tool memcheck --error-exitcode 13 build/eight146/eight_window.exe 146 B` and save combined output to `results/v146-memcheck-B.log`. Each isolated run checks one complete 6,144-position strip in both arms. Use the regular seeds below to include all boundary cases.
4. Run the executable without instrumentation using seeds 146 and 147 as its single argument in separate processes. Keep stdout, stderr and Get-FileHash JSON as `results/v146-strip-SEED` with `.csv`, `.err`, `.hash` extensions.
5. Run Nsight Compute separately with `--profile-from-start off --clock-control none` and the metrics in `order92.FIELDS`. Use arguments `146 4` and `146 5` with prefixes `profiles/v146-strip-B`. Preserve the reports, JSON string argument arrays in `.args` and Get-FileHash JSON in `.hash`. Export `--page raw --csv --print-units base` to the prefix plus `-raw.csv`. Run `python tools/strip146.py export` for the [ten-pass comparisons](v146-summary.csv), [control disassembly](v146-engine.csv), [strip fingerprints](v146-strip-isa.csv) and [counter checks](v146-compute.csv). These strip measurements exclude model setup, attention and verification.


## v144 alternate draft positions

[Analysis](../docs/DRAFT_ALTERNATES.md) · [Per-turn replay](v144-sibling.csv) · [Independent timing estimates](v144-sibling-cost.csv)

Run `python tests/side144_case.py` and `python tools/side144.py` offline. Reproduction requires the private v62 fixed and v65 review proposal archives. Build the CPU target `proposal_replay` in Release mode. From the repository root run the following once with unused output names in a private results directory.

```powershell
./build/eight146/proposal_replay.exe results/v62-audit-fixed/proposals.bin siblings > results/v144-fixed.csv
./build/eight146/proposal_replay.exe results/v65-audit-agent/proposals.bin siblings > results/v144-agent.csv
python tools/side144.py export
```

The rank files stay private. The offline replay requires the original predecessor and successor codebooks plus each recording's `draws.csv`, `first.csv`, `pred.csv` and `reuse.csv`. It checks all seven original leaders and confidences before scoring alternate decisions. The request durations are estimated using each of four measured v131 control starts from v142 and v143. There is no live branch in the engine.


## v143 combined prefill

[Results](../docs/COMBINED_PREFILL.md) · [Flags and run order](../tools/trials143.py) · [Every request](v143-trials.csv) · [Verification widths](v143-rounds.csv) · [Temperature and power](v143-power.csv)

With Python assertions enabled, check the published measurements offline.

```powershell
python tools/isa142.py
python tools/session143.py
python tools/phase142.py 143
python tools/joint143.py
python tools/trials143.py
python tools/sweep121.py 143
python tools/request_pairs.py 143
python tools/variation142.py 143
python tools/goal_budget.py --latest
```

Use new labels for replication. Use the exact v142 SM 86 executable for both arms in this series. Confirm its [hash](v143-checks.csv), the archived v131 inputs, GPU availability and the host and device budgets. Keep [v142's packed checks](v142-packed.csv) and the [v137 selector checks](../docs/COMPACT_ATTENTION.md) available.

1. For a separate four-turn Systems trace, use `python tools/session143.py capture` followed by `python tools/session143.py export`. Reconcile the old and new [projection windows](v143-phase.csv) with `python tools/phase142.py 143 export`. Run `python tools/joint143.py export` on the checked CSV files for v131, v137, v142 and v143. Check the disjoint [sweep budgets](v143-joint.csv) separately from summed launch times.
2. Preview `./tools/paired99.ps1 -Version 143`. Use `-Step 1` through `-Step 8` in order, once each. Stop on any failed validation. The control uses v131 settings. The candidate adds `--signed-prompt --bounded-values --prompt-filter`. No restoration, row aging or profiler runs enter these timings.
3. Run `python tools/trials143.py export` against the original local archives. Preserve all [attempts](v143-attempts.csv), [clocks](v143-clocks.csv), [resource samples](v143-hardware.csv), [sweeps](v143-chunks.csv) and [tool waits](v143-waits.csv). Keep private model inputs, generated text, binary files and trace databases out of the repository.


## v140 through v142 signed Q8 projections

[Analysis](../docs/SIGNED_PROMPT.md) · [Production path](../src/signed_prompt.cuh) · [Probe](../tests/byte_q8.cuh) · [Run order](../tools/trials142.py)

To check published records offline with Python assertions enabled, use

```powershell
python tools/reuse97.py
python tools/mix140.py
python tools/isa142.py
python tools/session142.py
python tools/phase142.py
python tools/trials142.py
python tools/sweep121.py 142
python tools/request_pairs.py 142
python tools/variation142.py
python tools/goal_budget.py --latest
```

For a fresh experiment use new labels and paths. The exports below pin the original executable hashes. Keep private model state, binary archives and profiler reports local. Check idle GPU and host headroom before each process. Retain the 640 MiB floor for all replies.

1. At `0da51d8` build SM 86 Release targets `byte_q8` in `build/bytes140` and `mixed_bytes` in `build/bytes141`. Use the nine verified [v90 inputs](v90-compute.csv) under `results/q8-samples`. Run each executable with `check` under Compute Sanitizer memcheck with `--error-exitcode 13`, saving combined output to `results/v<version>-memcheck.log`.
2. Run each executable unprofiled with the version number and version + 1 separately as numeric seeds. Save stdout, stderr and Get-FileHash JSON under `results/v<version>-byte-<seed>` with `.csv`, `.err` and `.hash` extensions. Run `profile` separately with Nsight Compute, `--clock-control none --profile-from-start off` and the metrics from `order92.FIELDS`. Keep `.ncu-rep`, `.hash` and `.args` with the JSON string `"profile"` under `profiles/v<version>-byte`. Export `--page raw --csv --print-units base` to the prefix plus `-raw.csv`. Use `python tools/reuse97.py export <version>` then `python tools/mix140.py export <version>` to check times and executed instruction counts.
3. For v142 build `spec150` and `mixed_bytes` in `build/signed142`. Run `mixed_bytes.exe packed` normally and under memcheck. Keep stdout in `results/v142-packed.csv` and combined sanitizer output in `results/v142-memcheck.log`. Run `python tools/isa142.py export` to check all [packed cases](v142-packed.csv) and [kernel fingerprints](v142-instructions.csv).
4. Capture an independent four-turn review with `python tools/session142.py capture`. Run `python tools/session142.py export`, `python tools/sweep121.py 142 trace` and `python tools/phase142.py export`. Check all 60,080 replacement launches, [product counts](v142-products.csv), [sweeps](v142-sweeps.csv) and [target rounds](v142-targets.csv) against the v131 capture.
5. Preview `./tools/paired99.ps1 -Version 142`, then run steps 1–8 once in order with `-Step`. Stop on any validation failure. Both settings use the v131 schedule with paired values. Only the candidate adds `--signed-prompt`. Keep v137 settings and row aging disabled. Use `python tools/trials142.py export` for the [unprofiled requests](v142-trials.csv), [per-width rounds](v142-rounds.csv), [clock log](v142-clocks.csv) and [power windows](v142-power.csv).


## v139 shorter expert loops

Read [the decision](../docs/LIVE_GATE.md#v139-shorter-k-loops) and run `python tools/steps139.py` offline. Build the SM 86 Release target `step_gate` in `build/steps139` with the [model](#model-files) in place. Verify the route file `results/v64-route.bin` against [the v131 hash](v131-checks.csv). Use distinct paths when repeating these steps.

1. Run `compute-sanitizer --tool memcheck --error-exitcode 13 build/steps139/step_gate.exe 139 4` and repeat with the final argument `5`. Save combined output as `results/v139-memcheck-<bits>.log`.
2. Run `build/steps139/step_gate.exe 139` and `build/steps139/step_gate.exe 140` independently. Use `results/v139-strip-<seed>` with extensions `.hash` for Get-FileHash JSON, `.csv` for stdout and `.err` for stderr.
3. Capture the two memcheck invocations again with Nsight Compute replacing the sanitizer. Use `--clock-control none --profile-from-start off` and the metrics from `order92.FIELDS`. Save a report, executable hash JSON and two-element argument array JSON under `profiles/v139-strip-<bits>` with extensions `.ncu-rep`, `.hash`, `.args`. Export `--page raw --csv --print-units base` to the same prefix plus `-raw.csv`. Expect 96 launches per format.
4. Run `python tools/steps139.py export` with the original executable, cuobjdump and local artifacts. It verifies the two hashes for the production gate, 35 other common kernels, 192 kernel records, 4,224 timing and correctness rows and all measured input lifetimes.

## v138 gate occupancy

Read [the resource screen](../docs/LIVE_GATE.md#v138-resident-warps) and run `python tools/warps138.py` offline. To reproduce on an idle SM 86 device, build the `gate_residency` target in `build/warps138`. Run `build/warps138/gate_residency.exe > results/v138-gate.csv` in PowerShell 7.4+ and `python tools/warps138.py export` with the matching binary. The [probe](../tests/gate_residency.cu) queries CUDA function attributes and the occupancy API without launching the gate. The export uses cuobjdump for the [instruction counts and fingerprints](v138-gate.csv). No weights or private route captures are required.

## v134 through v137 compact attention

[Evidence and decisions](../docs/COMPACT_ATTENTION.md) · [Selector](../src/short_list.cuh) · [Value split](../src/value_quads.cuh) · [Profile comparison](../tools/session137.py) · [Start order](../tools/trials137.py)

Check the published tables without running inference. Leave assertions enabled.

```powershell
python tools/tiles94.py
python tools/filters135.py
python tools/reuse97.py
python tools/edges131.py 137
python tools/isa137.py
python tools/session137.py
python tools/trials137.py
python tools/sweep121.py 137
python tools/request_pairs.py 137
python tools/goal_budget.py --latest
```

The following export steps use private captures, local binary hashes and new output paths. Keep the GPU idle before each step and the 640 MiB guard intact. Use commit `5656f4a` for the two probe binaries. Each timing pass saves stdout, stderr and Get-FileHash JSON under `results/<prefix>-<seed>` with extensions `.csv`, `.err` and `.hash`. Store memcheck output under `results/v<version>-memcheck.log`. Use the v130 Nsight Compute procedure with each indicated profile prefix and separate profiler invocations.

1. Build `value_limits` in `build/limits134`. Use the v93 selections with seeds 134 and 135, then `134 memcheck` under Compute Sanitizer and `134 profile` under Compute. Prefix `v134-tiles`. Run `python tools/tiles94.py export 134`. The diagnostic arm has a different instruction hash from v133. Preserve both binaries.
2. With NumPy and the v98 captured score panels, run `python tools/filters135.py export` to reconstruct [filter counts](v135-filters.csv). Build `short_list` in `build/short136` and use the same panels. Run `check` normally and under memcheck, time seeds 136 and 137 and collect `profile` under Compute. Prefix `v136-short`. Run `python tools/reuse97.py export 136`.
3. Build `spec150`, `edge_bounded` and `short_list` in `build/bound137`. Follow the v131 boundary procedure with seeds 137 and 138, memcheck `137 --boundaries` and prefix `v137-edge`. Repeat `short_list.exe check`. Export with `python tools/edges131.py 137 export` and `python tools/isa137.py export`.
4. Run `python tools/session137.py capture`, then `python tools/session137.py export` and `python tools/sweep121.py 137 trace`. Compare [sweeps](v137-sweeps.csv) and [disjoint times](v137-timeline.csv) against the archived v131 review. Check the two selector grids and the 33 splits including the tail.
5. Preview `./tools/paired99.ps1 -Version 137`. Use `-Step 1` through `-Step 8` once each in order. Check each exit status. The same executable uses v131 settings on both sides. Only the candidate adds `--bounded-values --prompt-filter`. Both leave `--quad-values` and `--row-aging` off. Use `python tools/trials137.py export` to save [requests](v137-trials.csv), [rounds](v137-rounds.csv), [clock samples](v137-clocks.csv) and [board estimates](v137-power.csv).

## v132 and v133 four value components

[Measurements](../docs/VALUE_QUADS.md) · [Replay kernel](../src/value_quads.cuh) · [Full profile](../tools/session133.py) · [Run order](../tools/trials133.py)

The following commands read the saved evidence offline. Leave Python assertions enabled.

```powershell
python tools/tiles94.py
python tools/edges131.py 133
python tools/isa133.py
python tools/session133.py
python tools/trials133.py
python tools/sweep121.py 133
python tools/request_pairs.py 133
python tools/goal_budget.py --latest
```

For a fresh run follow the v130–131 procedure below in separate working paths. Export scripts pin the original binary hashes and require local archives. Preserve the same workload, safety floors and one GPU job at a time.

1. In `build/quads132` build `value_quads` at commit `b3d936c` with the v93 selections. The reference now runs v131's full paired kernel. Use seeds 132 and 133, `132 memcheck` and `132 profile` in place of the v130 invocations. Use the `v132-tiles` prefix for the timing and profiler artifacts and `results/v132-memcheck.log` for the sanitizer output. Run `python tools/tiles94.py export 132` to check reference disassembly, invocation order, full coverage and [per-case times](v132-tiles.csv).
2. For v133 build `spec150` and `edge_quads` in `build/quads133`. Run `edge_quads.exe` with seeds 133 and 134, then compute-sanitizer memcheck with `133 --boundaries`. Use `v133-edge-<seed>` and `v133-memcheck.log` under results. Run `python tools/edges131.py 133 export` and `python tools/isa133.py export`.
3. Capture one instrumented four-turn review with `python tools/session133.py capture`. Run `python tools/session133.py export` and `python tools/sweep121.py 133 trace`. Use the [v131 profile](v131-sweeps.csv) for the split, graph and copy comparison.
4. Preview `./tools/paired99.ps1 -Version 133` and run `-Step 1` through `-Step 8` in order, checking each result before continuing. Both arms use `--pair-values` on the v133 executable. Only the candidate adds `--quad-values`. Run `python tools/trials133.py export` to preserve all [requests](v133-trials.csv), [clock windows](v133-power.csv) and [per-width rounds](v133-rounds.csv).

## v130 and v131 paired attention values

[Evidence and design](../docs/VALUE_PAIRS.md) · [Probe](../tools/tiles94.py) · [Timeline](../tools/session131.py) · [Requests](../tools/trials131.py)

For an offline check run the following from the repository root with assertions enabled. The first command includes the older v94–96 controls. No private model or prompt files are needed to read the committed measurements.

```powershell
python tools/tiles94.py
python tools/edges131.py
python tools/isa131.py
python tools/session131.py
python tools/trials131.py
python tools/sweep121.py 131
python tools/request_pairs.py 131
python tools/goal_budget.py
```

For a fresh replication use separate paths and record new binary hashes. Original exports verify the archived binaries and require private inputs, the local Nsight traces, unmodified v117 controls and frozen v57 review. Keep a single GPU job with at least 23,000 MiB free before launch, the 640 MiB reply guard and 16 GiB host reserve. Run the build commands in the developer shell described above.

1. Build the `value_pairs` target in `build/values130`. Use the v93 selections and the v94–96 procedure below with seeds 130 and 131. Save the executable hash, stdout and stderr under `results/v130-tiles-<seed>`. Run memcheck with `130 memcheck` and collect the separate Nsight Compute pass with `130 profile`, the metrics from `order92.FIELDS` and `--profile-from-start off`. Export raw CSV in base units under `profiles/v130-tiles`. Run `python tools/tiles94.py export 130`.
2. Build `spec150` and `edge_pairs` in `build/pairs131`. Run `edge_pairs.exe` separately with seeds 131 and 132. Save stdout, stderr and Get-FileHash JSON as `results/v131-edge-<seed>.csv`, `.err` and `.hash`. Save `compute-sanitizer --tool memcheck --error-exitcode 61 build/pairs131/edge_pairs.exe 131 --boundaries` output to `results/v131-memcheck.log`. Run `python tools/edges131.py export` and `python tools/isa131.py export`.
3. Run `python tools/session131.py capture` then `python tools/session131.py export`. Compare all four turns and the 61,623,680-byte prefill routing stream before timing clean runs. For the three profiled sweeps, `python tools/sweep121.py 131 trace` separates attention splits from index scoring and selection. Combine remains in the other column.
4. Preview `./tools/paired99.ps1 -Version 131`. Use steps 1–8 in order with `-Step` and check each exit status before proceeding. Do not reuse completed labels. Only the candidate sets `--pair-values`. Both sides run the v131 binary with the v117 options. Keep row aging and the three-tile gate off. Export with `python tools/trials131.py export`. Use the unprofiled [requests](v131-trials.csv) for speed. [Clock samples](v131-clocks.csv) and [board energy estimates](v131-power.csv) describe the observed intervals.

## v126–129 expert intersections and eviction

[Results and decision](../docs/EXPERT_INTERSECTIONS.md) · [Route accounting](../tools/intersect126.py) · [Retention replay](../tools/retention127.py) · [Agent comparison](../tools/trials128.py)

Run `python tools/intersect126.py`, `python tools/retention127.py`, `python tools/isa128.py` and `python tools/trials128.py` offline with assertions enabled. The first three scripts check route statistics against the reference, summarize each replacement rule and verify the two new GPU kernels against the inventory of 515 prior ones. The last checks per-turn generation and timing evidence against the reference and reconciles all measured layer misses with their predictions.

The following procedure uses archived builds, local weights, the frozen review and private v121 controls. Preserve existing artifacts. Give new observations fresh labels and keep a single GPU workload with at least 23,000 MiB free before each start. The trace switches write diagnostic data and never supply routes or proposals to the engine.

1. Run `tools/intersect126.ps1 -Capture -Step 0` for the v121 executable with v117 settings, route tracing and draw tracing. The opening contains 192,574 tokens. Run `python tools/intersect126.py export` then `python tools/retention127.py export`. Only the aggregated counts and fingerprints go into version control.
2. Build Release SM 86 `spec150` in `build/aging128`. Run `python tools/isa128.py export` on the pinned executable. Run `tools/intersect126.ps1 -Capture -Step 1` to check the same inputs with `--row-aging` and `--cold-separate`. Run `python tools/trials128.py 1` to check all draws, ordered logical expert IDs, miss counts, generated IDs and bytes before measuring speed.
3. Run steps 2, 3, 4 and 5 of the same PowerShell script in order. Each starts an independent fresh session with tracing disabled. They run aging, control, control, aging. Clock sampling is enabled on both sides. Run `python tools/trials128.py export` to generate the [audit](v128-audit.csv), [turns](v128-trials.csv), [hardware](v128-hardware.csv), [clocks](v128-clocks.csv) and [clock summary](v128-clock-summary.csv). Exclude the diagnostic rows from speed comparisons.

Run `python tools/reuse129.py` to check [resident round costs](v129-reuse.csv) or append `export` to regenerate the table from the published intersections and target intervals. Keep the four warm quartiles distinct from the separate one-fill and multiple-fill groups.

## v124 and v125 activation lifetimes and shared scales

[Study and tables](../docs/LIVE_GATE.md) · [v124 timings](v124-strip.csv) · [v125 timings](v125-strip.csv) · [Audit](../tools/live124.py)

Run `python tools/live124.py` offline. This verifies the reference fingerprints, rebuilds paired summaries, checks the input lifetime records and matches the Nsight Compute grids. For new trials use fresh labels and an idle GPU with at least 23,000 MiB free.

1. Build Release SM 86 targets `live_gate` in `build/live124` and `bound_gate` in `build/live125`. Use the documented model and the frozen `results/v64-route.bin` matching [v121](v121-checks.csv). Run each executable with the version and version + 1 as separate single-argument invocations. Keep stdout in `results/vVERSION-strip-SEED.csv`, stderr in `.err` and the executable's `Get-FileHash` JSON in `.hash`.
2. For BITS 4 and 5, run `compute-sanitizer --tool memcheck --error-exitcode 61 EXE VERSION BITS` and save combined output to `results/vVERSION-memcheck-BITS.log`. Run `ncu --profile-from-start off --metrics METRICS -o BASE EXE VERSION BITS` with comma-separated values from `tools/order92.py`'s `FIELDS` and BASE set to `profiles/vVERSION-strip-BITS`. Save the JSON string array of arguments in `.args` and the executable hash as above. Run `ncu --import BASE.ncu-rep --page raw --csv --print-units base` to create `BASE-raw.csv`.
3. `python tools/live124.py 124 export` and `python tools/live124.py 125 export` require the original pinned builds, private files and cuobjdump. Each checks all 37 shared kernels against v121 before extracting the compiled load and multiply-add positions.

## v122 and v123 shared expert overlap

[Method, timing and Nsight results](../docs/SHARED_CPU.md) · [Direct strips](v122-strip.csv) · [Replay strips](v123-strip.csv) · [Direct overlap](v122-overlap.csv) · [Replay overlap](v123-overlap.csv)

Run `python tools/share122.py` offline. This checks both sets of instruction hashes, reconstructs pairs from every timing and audits the copy and callback intervals. These are standalone projection tests. No server or engine flag is needed.

1. Build Release SM 86 targets `shared_cpu` in `build/share122` and `shared_graph` in `build/share123`. Use the frozen model and `results/v64-route.bin` matching the routes SHA-256 in [v105](v105-checks.csv). Check for an idle GPU with at least 23,000 MiB free before each start. Use fresh labels for repeats.
2. Run each executable at the repository root with its version as the first seed and then version + 1 as the second seed, each in a new process. For example, run `build/share123/shared_graph.exe 123` then `build/share123/shared_graph.exe 124`. Save stdout and stderr separately as `results/vVERSION-strip-SEED.csv` and `.err`. Store the executable's `Get-FileHash` output as JSON in the adjacent `.hash`. Use UTF-8.
3. For each version, run `compute-sanitizer --tool memcheck --error-exitcode 61 EXE VERSION BITS` for BITS 4 and 5. Preserve combined output in `results/vVERSION-memcheck-BITS.log`. Capture each separately with `nsys profile -t cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop`, adding `--cuda-graph-trace=node` for v123. Pass the same arguments to the probe. Save `profiles/vVERSION-share-BITS.nsys-rep`, export SQLite to the adjacent `.sqlite`, record the executable hash as above and save the two arguments as a JSON string array in `.args`.
4. `python tools/share122.py 122 export` and `python tools/share122.py 123 export` rebuild the published tables from the archived executables and private input, log and profiler files. The exporter pins the original binary hashes. Keep new runs separate.

## v121 integrated three-tile gate

[Whole-request decision](../docs/TRIPLE_GATE.md#v121-paired-requests) · [Control windows](v121-control.csv) · [Trial windows](v121-windows.csv)

1. Build Release SM 86 `spec150` and `relaxed_gate` in `build/gate121`. Run the rebuilt probe with seed 121 and the individual 4 and 5 arguments under Compute Sanitizer memcheck. Use `python tools/isa121.py export` to check all engine and probe kernels. Exports require the archived binaries and private inputs. Use new labels and fingerprints for rebuilds.
2. Use v117 settings plus `--triple-gate` (PowerShell `-TripleGate`). Require the quad gate and disable folded Q6_K stores. Run `python tools/session121.py capture` on an idle GPU and `python tools/session121.py export` with the v117 capture available. This checks the order, widths, grids and timing of each six-chunk window.
3. Stop profiling. Inspect `.\tools\paired99.ps1 -Version 121` and run each unused `-Step` from 1 through 8 in order. Preserve the clocks, input hashes, module observations and all attempts. Use `python tools/trials121.py export`.
4. Offline run `python tools/isa121.py`, `python tools/session121.py`, `python tools/trials121.py`, `python tools/request_pairs.py 121` and `python tools/sweep121.py`. The last command reports exclusive prefill costs and paired time differences by sweep.

## v119 and v120 three-tile gate probes

[Design and results](../docs/TRIPLE_GATE.md) · [Initial timings](v119-strip.csv) · [Revised timings](v120-strip.csv)

Build Release SM 86 `triple_gate` in `build/triple119` and `relaxed_gate` in `build/relaxed120`. The former requests three blocks per SM and the latter two. Follow the [v118 route check](#v118-three-tile-gate-counts) and verify `results/v64-route.bin` against the v117 route hash. Keep each binary and its hash with the raw results. Rebuilds need separate artifact labels and identities.

Run each probe with its version number and the next integer as separate seeds, redirecting stdout and stderr to `results/vVERSION-strip-SEED.csv` and `.err`. Save executable Get-FileHash JSON as `.hash`. Before timing, run Compute Sanitizer memcheck with the version as seed and a second argument of 4 then 5, using `--error-exitcode 61` and saving `results/vVERSION-memcheck-BITS.log`. Collect those two cases separately under Nsight Compute using `--profile-from-start off` and the metrics from `tools/order92.py` FIELDS. Save `profiles/vVERSION-strip-BITS.ncu-rep`, JSON argument list `.args` and binary `.hash`. Export the raw page in base units to the matching `-raw.csv`.

Use `python tools/triple119.py 119 export` and then `python tools/triple119.py 120 export` with original private artifacts. Run `python tools/triple119.py` offline on the checked-in evidence.

## v118 three-tile gate counts

See the [method and estimates](../docs/OPTIMIZATION_ROADMAP.md#v118-three-tile-gate-screen) and [table](v118-tail.csv). Run `python tools/tail118.py` offline. Regeneration with `export` requires the original v117 private route data and Systems SQLite export. These are counts and modeled costs. The later [v121 integration](#v121-integrated-three-tile-gate) is opt-in.

## v116 and v117 post-attention mixer

[Design and results](../docs/INJECTED_MIXER.md) · [Event timings](v116-mixer.csv) · [Counter samples](v116-compute.csv) · [Control](v116-windows.csv) · [Candidate](v117-windows.csv)

1. Run `python tools/inject_cost.py` for the eligible v114 stages. The optional `export` needs the original v114 Systems trace. Build Release SM 86 target `inject_mixer` in `build/inject116`. With no other GPU work, run the probe with seeds 116 through 119. Save each stdout as `results/v116-mixer-SEED.csv` with the executable's Get-FileHash JSON in the matching `.hash`. Run memcheck with `--error-exitcode 42`.
2. Collect `inject_mixer.exe 116 profile` separately with Nsight Compute, `--profile-from-start off` and the metrics from `tools/counters78.py`. Record the binary hash and JSON argument list beside `profiles/v116-mixer.ncu-rep`. Export the raw page in base units to `profiles/v116-mixer-raw.csv`. Use `python tools/inject116.py export` to check instructions, event pairs and counters.
3. Build `spec150` and `inject_mixer` in `build/inject117`. Recheck memcheck on seed 117. Use `python tools/isa117.py export` before timing. The archive checks require original binary hashes and private session inputs. Use separate identities and unused labels for rebuilds. Compare v114 against the same settings plus `--inject-mixer` (PowerShell `-InjectMixer`). Keep `--fold-mixer` on for both.
4. Run `python tools/session117.py capture` then `python tools/session117.py export` with an idle GPU. Stop profiling before running `.\tools\paired99.ps1 -Version 117 -Step N` sequentially for N from 1 through 8. Preserve every start. Run `python tools/trials117.py export`.
5. Offline, use the Python checks above without arguments, then `python tools/request_pairs.py 117` and `python tools/sweep117.py`. The latter accepts `trace` for the disjoint prefill breakdown alone. Run `python tools/width117.py` to compare [one- and two-row verification costs](../docs/AGENT_ROUNDS.md#v117-narrow-verification-costs) across four archived captures.

## v115 draft reuse

[Method and results](../docs/AGENT_ROUNDS.md#v115-reusing-unused-draft-positions) · [Per-turn counts](v115-suffix.csv) · [Time estimates](v115-prices.csv)

Run `python tools/reuse115.py` to check the aggregate tables against all eight v114 starts. `python tools/reuse115.py export` requires the private v65 agent and v62 fixed proposal audits and CPU ranking artifacts. It checks the v114 review draw hash and reprices widths using both arms of v114. Results are offline sensitivity estimates with 0, 1.25 and 1.50 ms of credit per avoided draft. No live policy or sampler change is involved.

## v114 mixer integration

[Engine and profile](../docs/FOLDED_MIXER.md#v114-engine-integration) · [Mixer intervals](v114-mixer.csv) · [GPU partition](v114-timeline.csv)

1. Build `spec150` and `fold_mixer` in `build/mix114` with the Release SM 86 toolchain. Compare the original executable and rebuilt probe using `python tools/isa114.py export`. Rebuilt binaries need separate identities and fresh artifact labels. The original probe command under Compute Sanitizer memcheck with `--error-exitcode 42` is `fold_mixer.exe 114`.
2. Use v105 with `--pack-norm` and `--prompt-taps`. Change only `--fold-mixer` (PowerShell `-FoldMixer`). Keep general folding, Q6_K store folding, packed recurrent input and concurrent selection off. Run `python tools/session114.py capture` on an idle GPU followed by `python tools/session114.py export`. These commands require the original private v105 artifacts. The export checks route and draw parity and both kernel partitions.
3. Inspect `.\tools\paired99.ps1 -Version 114`. With unused labels, run `-Step 1` through `-Step 8` sequentially. Stop profiling first. Keep the input hash checks and the live module observer. Preserve all attempts and use `python tools/trials114.py export` for the paired results.
4. Offline checks use `python tools/isa114.py`, `python tools/session114.py`, `python tools/trials114.py`, `python tools/request_pairs.py 114` and `python tools/sweep114.py`. The last check reports separate mixer and remaining Q8 time, then unprofiled paired differences by sweep.

## v113 folded residual mixer

[Analysis and integration conditions](../docs/FOLDED_MIXER.md) · [Events](v113-mixer.csv) · [Order comparisons](v113-summary.csv) · [SM 86 counters](v113-compute.csv) · [Kernel identities](v113-instructions.csv)

Run `python tools/mixer113.py` offline. The saved measurements contain four seeds, two batch sizes, twenty passes and four arms per pass. The 640 rows exclude warm-ups. Each event covers eight calls. For fresh measurements use distinct labels, record the executable identity in each process and keep the original records.

1. Build `fold_mixer` and `packed_norm` using Release C++17 and CUDA 13.3 on SM 86 in `build/mixer113`. Use `python tools/mixer113.py isa` with the original executable to compare five packed control kernels and the folded projection against v112. The export commands bind to the original executable hash. Register rebuilt binaries and new paths separately.
2. On an idle device, run `compute-sanitizer --tool memcheck --error-exitcode 42` on each executable with argument `113`. This exercises all four layers at both batch sizes.
3. Run `fold_mixer.exe 113 profile` under Nsight Compute with `--profile-from-start off` and the metrics from `tools/counters78.py`. Export the raw page as CSV with base units. Capture 17 launches. Keep the original report, raw table, hash and argument list together under the `profiles/v113-mixer` stem.
4. Run `fold_mixer.exe` unprofiled in separate processes with seeds 113 through 116. Keep CSV stdout, stderr and the Get-FileHash JSON under each `results/v113-mixer-SEED` stem. Use `python tools/mixer113.py export` only when rebuilding the public records from the original artifacts. All timings describe the complete isolated mixer. No request or serving throughput is measured by this probe.

## v112 folded Q6 windows

[Implementation and trace evidence](../docs/ROUTE_FOLD.md#v112-engine-integration)

1. Build `spec150`, `fold_store` and `fold_routes` in `build/fold112` on the same Release SM 86 toolchain. Use the frozen v105 inputs and settings. The candidate adds only `--fold-q6` (PowerShell `-FoldQ6`). It requires `--quad-gate` and conflicts with `--q6-blocks`. Keep `--lane-delta` off.
2. With the original build run `python tools/isa112.py export`. Verify the 500 common and five new instruction hashes. On an idle GPU, check `fold_store.exe 111 4` and `fold_store.exe 111 5` under Compute Sanitizer memcheck with `--error-exitcode 61`. Check `fold_routes.exe 109 4` and `fold_routes.exe 109 5` separately.
3. Use `python tools/session112.py capture` on an idle GPU, then `python tools/session112.py export`. The trace analysis needs the original v105 reference artifacts. Preserve all raw files locally. Use fresh labels and verified identities for new builds.
4. List the eight processes with `.\tools\paired99.ps1 -Version 112`. On a clean reproduction, launch each with `-Step 1` through `-Step 8` in order, without a profiler. The launcher checks dependencies before timing, records the five live CUDA libraries and validates preceding starts. Never overwrite occupied labels.
5. Use `python tools/trials112.py export` to produce the paired dataset. Offline checks use `isa112.py`, `session112.py` and `trials112.py` without `export`. Run `python tools/request_pairs.py 112` for timing and output checks and `python tools/sweep112.py` for the profile partition, historical control range and unprofiled sweep differences.

## v111 matched routed gate stores

[Control repair and results](../docs/ROUTE_FOLD.md#v111-matched-controls)

Use the [v110 method](#v110-routed-gate-stores) with `build/store111/fold_store.exe`, version 111 and timing seeds 111 and 112. First confirm that all 25 shared 1,536-position kernel instruction hashes match v105. Use `python tools/route111.py export` with the verified build and local captures. Offline, run `python tools/fold_routes.py`, `python tools/route109.py`, `python tools/route110.py`, `python tools/route111.py` and `python tools/route_cost.py`. The v110 check verifies the two archived mismatches. Discard v110 timings for decisions. The corrected screen permits no changes to common kernels.

## v110 routed gate stores

[Producer and reader](../docs/ROUTE_FOLD.md#v110-permuting-the-gate-stores) · [v109 procedure](#v109-routed-down-reduction)

The v110 control had two mismatched instruction hashes. For historical reproduction only, use commit `2221d15`. Build `fold_store` in `build/store110`. Repeat the v109 procedure with version 110, seeds 110 and 111, and `tools/route110.py`. The two sanitizer and Compute calls use argument pairs `110 4` and `110 5`. The host layout check in `tools/fold_routes.py` covers both versions.

Use `python tools/route_cost.py export` with the original local v105 Systems SQLite file to extract the interval from route distribution through the last down kernel of every full six-chunk window. Run `python tools/route_cost.py` offline to check the sequence totals against `v105-shapes.csv` and price both experiments by weight format. These are projections from standalone event timings. Full-request trials remain necessary.

## v109 routed down reduction

[Method and results](../docs/ROUTE_FOLD.md) · [Frozen route inputs](#v86-through-v89-down-projections-and-residual-mixing)

Build the standalone `fold_routes` target in `build/fold109` with the same Release SM 86 toolchain and checkpoint as the earlier grouped expert tests. Use a private copy of `results/v64-route.bin` with the routes SHA-256 from `v105-checks.csv`. Use an idle GPU. Keep raw captures and model data local. The existing export scripts require the original verified binaries. New builds need separate labels and verified hashes.

1. Run `python tools/fold_routes.py`. Run `compute-sanitizer --tool memcheck --error-exitcode 61 build/fold109/fold_routes.exe 109 4` and repeat with 5. Save combined output as `results/v109-memcheck-<gate>.log`.
2. Use Nsight Compute with `--profile-from-start off` and `--metrics` set to the comma-separated values of `tools/order92.py`'s `FIELDS`. Pass the same two argument pairs in separate processes. Keep all 48 kernels per report. Store each report, executable Get-FileHash JSON and argument string array under `profiles/v109-strip-<gate>` with extensions `.ncu-rep`, `.hash` and `.args`. Export `--page raw --csv --print-units base` to that path with suffix `-raw.csv`.
3. Run the executable without a profiler, passing only seed 109, then only 110. Save stdout, stderr and Get-FileHash JSON as `results/v109-strip-<seed>` with extensions `.csv`, `.err` and `.hash`.
4. Run `python tools/route109.py export` with those artifacts, or `python tools/route109.py` for offline verification of the published results.

## v108 packed recurrent inputs

[Engine path](../docs/LANE_DELTA.md#v108-integration) · [Matched comparison](../docs/LANE_DELTA.md#paired-requests)

1. Build `spec150` under `build/lane108` with the same toolchain, models and histories as the v105 reference. Use v105 settings including `--prompt-taps`. Only the experimental arm adds `--lane-delta` (PowerShell `-LaneDelta`), which requires `--prompt-taps`.
2. On the original verified build run `python tools/isa108.py export` for GPU instruction hashes. Capture the separate four-turn Systems trace using `python tools/session108.py capture` on an idle GPU. Run `python tools/session108.py export` to check output, routes, sampling draws, sweep traffic, kernel counts and the recurrent interval. Preserve the private report locally.
3. Use `.\tools\paired99.ps1 -Version 108` to list the eight matched starts. In a clean reproduction, run one step at a time using `-Step 1` through `-Step 8`. Keep every result including failures. The launcher verifies original dependency hashes before the first process, records live CUDA modules, and validates the preceding steps. Preserve occupied labels. Use new paths and identities for other builds.
4. Run `python tools/trials108.py export` once the full series is available. The three offline checks use `isa108.py`, `session108.py`, and `trials108.py` without `export`. Use `python tools/request_pairs.py 108` for both orders and all timing gaps. Run `python tools/sweep108.py` to separate the Systems family totals and the unprofiled time saved by sweep.


## v106 and v107 recurrent inputs

[Designs, results and counter interpretation](../docs/LANE_DELTA.md) · [v104 replay protocol](#v104-recurrent-step-replay)

Use the same checkpoint, private projection samples and NVML setup as v104. Build `lane_delta` under `build/lane106` and `unroll_delta` under `build/unroll107`. Repeat the v104 check, memcheck, timing and Nsight Compute commands with the corresponding executable and version in the output paths. Use seeds 106 and 107 for v106, then 107 and 108 for v107. Each Compute report covers 72 launches. The harness checks both consecutive steps before timing.

Run `python tools/lane106.py export` and `python tools/unroll107.py export` with the original binaries and captures, or omit `export` to validate the published results offline. The analysis checks the inverse layout, order and timing of all 1,152 observations per version, kernel shapes and shared instruction hashes.

## v105 parallel prompt taps

[Engine path](../docs/PARALLEL_TAPS.md#v105-integration) · [Matched comparison](../docs/PARALLEL_TAPS.md#paired-requests)

1. Build `spec150` under `build/taps105` with the same toolchain, models and histories as the v89 reference. Use v89 settings with both `--prefill-select` and `--quad-index` disabled. Only the experimental arm adds `--prompt-taps` (PowerShell `-PromptTaps`), which requires `--group-delta`.
2. On the original verified build run `python tools/isa105.py export` for GPU instruction hashes. Capture the separate four-turn Systems trace using `python tools/session105.py capture` on an idle GPU. Run `python tools/session105.py export` to check output, routes, sampling draws, sweep traffic, kernel counts and the recurrent interval. Preserve the private report locally.
3. Use `.\tools\paired99.ps1 -Version 105` to list the eight matched starts. In a clean reproduction, run one step at a time using `-Step 1` through `-Step 8`. Keep every result including failures. The launcher verifies original dependency hashes before the first process, records live CUDA modules, and validates the preceding steps. Preserve occupied labels. Use new paths and identities for other builds.
4. Run `python tools/trials105.py export` once the full series is available. The three offline checks use `isa105.py`, `session105.py`, and `trials105.py` without `export`. Use `python tools/request_pairs.py 105` to see both orders and all timing gaps.

## v104 recurrent step replay

Use the [v90 inputs](#v90-and-v91-projection-replay-and-shared-gate-inputs) and local checkpoint. [Experimental method and results](../docs/PARALLEL_TAPS.md). Build `recurrent_step` under `build/taps104` with NVML. The original samples, traces and model data stay private.

1. Run `recurrent_step.exe check` and repeat under `compute-sanitizer --tool memcheck --error-exitcode 61`. Save the combined sanitizer output as `results/v104-memcheck.log`.
2. Time `recurrent_step.exe 104` and `recurrent_step.exe 105` separately. Record stdout, stderr and Get-FileHash JSON under `results/v104-step-<seed>` with extensions `.csv`, `.err` and `.hash`.
3. Profile `recurrent_step.exe profile` with Nsight Compute, `--profile-from-start off` and the comma-separated metric names in `tools/order92.py`'s `FIELDS.values()`. Keep all 87 captured launches. Save the report, executable hash JSON and argument JSON string `"profile"` under `profiles/v104-step` with extensions `.ncu-rep`, `.hash` and `.args`. Export `--page raw --csv --print-units base` to `profiles/v104-step-raw.csv`.
4. Use `python tools/taps104.py export` on the original verified build and captures. Run `python tools/taps104.py` for offline checks.

## v103 parallel prefill selection

[Implementation and analysis](../docs/QUERY_JOIN.md#v103-engine-integration) · [Score to first consumer](v103-joined.csv)

1. Build `spec150` under `build/select103`. Keep the v89 two-key scorer. The only experimental switch is `--prefill-select`. The corresponding `bench-agent.ps1` switch is `-PrefillSelect`. Use the original checkpoints, tool history and v89 reference inputs. Keep the original DLLs and CUDA compiler for instruction comparisons.
2. Run `python tools/isa103.py export` on the original build. For a new build, record the new identity and use new output names. Capture the separate four-turn Nsight Systems diagnostic with `python tools/session103.py capture` on an idle device. Use `python tools/session103.py export` followed by `python tools/joint103.py export` and `python tools/conv103.py export` to reconcile the trace against v89. Private traces include route and draw data. Preserve those locally.
3. On a clean replay setup, list the eight matched starts with `.\tools\paired99.ps1 -Version 103`. Run each step individually with `-Step 1` through `-Step 8`. The launcher hashes dependencies before the series, verifies actual CUDA modules by PID, and refuses occupied run labels. Keep logs and partial attempts. Leave the 640 MiB reply guard enabled. Run `python tools/trials103.py export` for the complete series. Do not rerun existing labels.
4. For offline verification drop the `export` arguments. Use `python tools/request_pairs.py 103` to compare both orders.

## v102 graph overlap

Use the [early, middle and late query captures](#v90-and-v91-projection-replay-and-shared-gate-inputs) and [index capture files](#v97-through-v99-projection-and-index-reuse). The [joined interval study](../docs/QUERY_JOIN.md) identifies mismatched layers and positions. Build `join_query` and `score_strip` under `build/join102` with NVML.

1. Run `score_strip.exe check` and then `compute-sanitizer --tool memcheck --error-exitcode 61 build/join102/join_query.exe check`. Keep combined sanitizer output in `results/v102-memcheck.log`.
2. Run `join_query.exe 102` and `join_query.exe 103` in separate processes. Record stdout, stderr and the executable's Get-FileHash JSON under `results/v102-join-<seed>` with extensions `.csv`, `.err` and `.hash`.
3. Profile `join_query.exe profile` separately with Nsight Systems using `--trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop`. Keep report, executable hash JSON and SQLite export under `profiles/v102-join`. Run `python tools/join102.py export` only on the original private captures and verified binary. Use `python tools/join102.py` to check the published timings and timeline.

## v100 and v101 projection and grid tests

[Study](../docs/WEIGHT_AND_GRID.md) · [Q8 comparison](v100-summary.csv) · [Q8 counters](v100-compute.csv) · [Routed schedule](v101-grid-counts.csv) · [Routed comparison](v101-balanced.csv) · [Routed counters](v101-compute.csv)

Run `python tools/reuse97.py`, `python tools/padding101.py` and `python tools/stride101.py` with assertions enabled to validate the published summaries. The original capture and export steps require the private artifacts and exact binaries. Use Release SM 86 and NVML, with the same [single-process preflight](../docs/PERFORMANCE_GOAL.md#correctness-safety-and-publication). Never overwrite a run, trace or input file.

- Build `expand_q8` in `build/expand100`. Use the [private v90 packed weights and activations](#v90-and-v91-projection-replay-and-shared-gate-inputs). Memcheck the `check` invocation. Run separately with seeds 100 and 101, then with `profile` for 63 Nsight Compute launches. Preserve timings, including setup, error logs and binary hashes under `results/v100-expand-*`. Use the same Compute settings as v97 and export via `python tools/reuse97.py export 100`.
- `python tools/padding101.py export` needs NumPy, gguf, the v99 local file manifest and the private routing file. It emits counts only. Build `stride_grid` in `build/stride101` and keep the original `results/v64-route.bin`, verified against the [v99 route hash](v99-checks.csv). Run `stride_grid.exe 101 4` and `stride_grid.exe 101 5` separately for memcheck and again for Compute, with 96 launches each after the profiler marker. Run `stride_grid.exe 101` and `stride_grid.exe 102` unprofiled, recording separate CSV, stderr and hashes under `results/v101-strip-*`. Use `python tools/stride101.py export` for the original artifacts.
- Use `compute-sanitizer --tool memcheck --error-exitcode 13` for the memory checks. Collect [the same metrics](../tools/order92.py) with clock control none, profiling from start off and base-unit CSV. Keep the Nsight reports local. Clock samples, all orders and per-pass event measurements are included in the CSVs.

## v97 through v99 projection and index reuse

[Study](../docs/INDEX_REUSE.md) · [Q8 observations](v97-span.csv) · [Q8 summary](v97-summary.csv) · [Synthetic profile](v97-index.csv) · [Captured samples](v98-samples.csv) · [Index observations](v98-score.csv) · [Index summary](v98-summary.csv) · [Compute counters](v98-compute.csv) · [Candidate instructions](v99-instructions.csv)

### Check the paired comparison

[Results and caveats](../docs/INDEX_REUSE.md#v99-paired-requests) · [All 40 replies](v99-trials.csv) · [Eight starts](v99-attempts.csv) · [Resource checks](v99-hardware.csv) · [Clock samples](v99-clocks.csv) · [Profiling intervals](v99-timeline.csv) · [Draw and route checks](v99-checks.csv)

Run `python tools/session99.py`, `python tools/trials99.py`, `python tools/request_pairs.py` and `python tools/goal_budget.py` offline with assertions enabled. The original trial labels are occupied. Use a new series and fresh output paths for any additional trials.

Use the [original workstation and preflight](../docs/PERFORMANCE_GOAL.md#correctness-safety-and-publication). The checked-in instructions and original local binary are pinned in [isa99.py](../tools/isa99.py). A rebuild on a different toolchain requires a new fingerprint and fresh control. The [launcher](../tools/paired99.ps1) uses v89 settings, 8 workers, process clock logging, a 640 MiB GPU floor, 16 GiB RAM floor and the original frozen inputs. Its default only displays the trial order and existing result directories.

```powershell
python tools/goal_budget.py
python tools/isa99.py
.\tools\paired99.ps1
```

The original sequence used `.\tools\paired99.ps1 -Step 1` through `-Step 8` in PowerShell 7, one at a time. The launcher uses the archived v89 path list to hash the v58 dependencies once per series. It records CUDA DLLs by live PID via `tools/modules99.ps1`. These records stay local. The first trial captured both with separate commands while the model was running. See the timing caveat in the study. Each step checks preceding results and refuses to overwrite its artifacts. Stop on failures. To recheck one trial use `python tools/trials99.py LABEL`.

| Steps | Workload | Order |
| --- | --- | --- |
| 1–2 | Frozen 74-file review, four turns per start | Four keys, then v89 |
| 3–4 | 150,000-token fixed, six replies per start | v89, then four keys |
| 5–6 | Same fixed workload | Four keys, then v89 |
| 7–8 | Same review | v89, then four keys |

Use one GPU process at a time. After the unprofiled trials, the separate diagnostic used `python tools/session99.py capture` with Nsight Systems, node-level graph tracing and 50 ms CUDA flushes. Run `python tools/session99.py export` **before** `python tools/trials99.py export`. Trial validation uses the trace's shape and timing tables. The diagnostic uses the frozen v89 source, adding only the candidate switch and audits. Its timing is excluded from qualification.

### Replay evidence

Run `python tools/index98.py`, `python tools/reuse97.py` and `python tools/isa99.py` offline with assertions enabled. For local reproduction, use CUDA 13.3, Release SM 86 builds with NVML, the [v90 private samples](#v90-and-v91-projection-replay-and-shared-gate-inputs) and [v93 selections](#v93-through-v96-sparse-attention). Keep all captured weights, activations, queries, keys, scores, IDs and text local. The original exports bind to the exact binaries and original capture paths. Use a new tag and recheck hashes for a fresh build.

- Build `index_panel` in `build/index97` and profile `index_panel.exe 256 POS 16 35` at 38400, 116736 and 190464. Use the two launches after the profiler marker. Build `span_q8` in `build/span97`.
- The v98 capture used `capture_index` from `build/index98` and `python tools/index98.py capture`, followed by `python tools/index98.py export`. It refuses to overwrite recordings. Build `score_strip` in `build/score98`. For the integrated candidate build `spec150` in `build/quad99`.
- For each replay executable run `compute-sanitizer --tool memcheck --error-exitcode 13 EXE check`. Time `span_q8.exe` separately with 97 and 98, and `score_strip.exe` with 98 and 99. These integers change execution order only. Preserve CSV stdout, stderr, executable hashes and logs. Run Nsight Compute separately with argument `profile`, clock control none, profile from start off, 36 and 72 launches respectively, and [the v92 metrics](../tools/order92.py). Export raw CSV in base units.
- The local `python tools/reuse97.py export 97` and `export 98` paths verify source hashes, trials, memcheck logs, compiled instructions and profiles. The [Q8](v97-estimate.csv) and [index](v98-estimate.csv) estimates use sweep counts. Neither is a request measurement.

## v93 through v96 sparse attention

[Study](../docs/QUERY_LOCALITY.md) · [Selection statistics](v93-locality.csv) · [Signed replay](v94-summary.csv) · [Matched replay](v95-summary.csv) · [Matched counters](v95-compute.csv) · [Wider groups](v96-summary.csv) · [Wider counters](v96-compute.csv) · [Rebuild](v95-rebuild.csv)

Run `python tools/selection93.py`, `python tools/tiles94.py` and `python tools/isa95.py` with assertions enabled to check the published evidence without CUDA or NumPy. The optional exports require original local artifacts.

Follow the [v89 configuration](#v86-through-v89-down-projections-and-residual-mixing) and [preflight](../docs/PERFORMANCE_GOAL.md#correctness-safety-and-publication) before each process. Use the original local review and the matching v89 profile. Keep every input-dependent list under ignored results. Use a Release SM 86 build with NVML. Stop on errors, use fresh paths and never overlap GPU jobs.

```powershell
cmake -S . -B build/selection93 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/selection93 --target capture_selection
python tools/selection93.py capture
python tools/selection93.py export
cmake -S . -B build/query94 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/query94 --target query_tiles
cmake -S . -B build/tiles95 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/tiles95 --target unsigned_tiles
cmake -S . -B build/wide96 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/wide96 --target wide_tiles
```

- The v93 capture requires a clean `results/selection93` destination and `profiles/v93-observe` stem. Its export requires NumPy to count duplicate IDs. The 90 files contain 256 rows of 512 little-endian 32-bit integers each. Their SHA-256 fingerprints are in the selection table. Check every file before replays.
- For each version V (94, 95 or 96) use the corresponding executable above. Run `compute-sanitizer --tool memcheck --error-exitcode 13 $exe $V memcheck` with combined output in `results/v<V>-memcheck.log`. Time separate invocations with seed V and V+1, passing only the seed. Save stdout, stderr and `Get-FileHash $exe | ConvertTo-Json` as `results/v<V>-tiles-<seed>.csv`, `.err` and `.hash`.
- Profile `$exe $V profile` separately. Use the [v92 Nsight Compute settings](#v92-balanced-gate-comparison) with 72 launches and stem `profiles/v<V>-tiles`. Preserve the argument strings, binary hash, report and base-unit CSV. Check the attention grids and corresponding combine grids separately.
- Use `python tools/tiles94.py export 94`, `python tools/tiles94.py export 95` and `python tools/tiles94.py export 96` for the original runs. Rebuild `spec150` and `query_tiles` in `build/verify95` before `python tools/isa95.py export`. The historical captures predate final source cleanup. For new measurements use separate stems and record new executable hashes. Require the same machine instructions for the control. The signed-index run is retained as a diagnostic only.

## v92 balanced gate comparison

[Study](../docs/BALANCED_GATE.md) · [Timings](v92-strip.csv) · [Twelve passes](v92-balanced.csv) · [Order sensitivity](v92-summary.csv) · [Counters](v92-compute.csv) · [Instruction fingerprints](v92-instructions.csv) · [v89 time by shape](v92-exposure.csv)

Use `python tools/goal_budget.py`, `python tools/critical92.py` and `python tools/order92.py` to check the published measurements offline with assertions enabled. Only the optional export steps need local artifacts.

On the original workstation use the [same route capture and weights](#v90-and-v91-projection-replay-and-shared-gate-inputs), Release SM 86, CUDA Toolkit 13.3 and NVML. Follow the [preflight](../docs/PERFORMANCE_GOAL.md#correctness-safety-and-publication) before each process. Keep timing and profiling separate. Use fresh filenames, stop on any error and retain the executable fingerprint.

```powershell
cmake -S . -B build/order92 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/order92 --parallel 2 --target balanced_gate
$exe = 'build/order92/balanced_gate.exe'
compute-sanitizer --tool memcheck --error-exitcode 13 $exe 92 4
compute-sanitizer --tool memcheck --error-exitcode 13 $exe 92 5
& $exe 92
& $exe 93
```

- For each seed, keep stdout, stderr and `Get-FileHash $exe | ConvertTo-Json` as `results/v92-strip-<seed>.csv`, `.err` and `.hash`. Keep combined sanitizer logs as `results/v92-memcheck-<bits>.log`. The two-argument mode checks one span at 130,816 in layer 2 or 25. It uses the same seed for both formats.
- Use Nsight Compute separately on `$exe 92 4` and `$exe 92 5` with `--clock-control none --profile-from-start off --launch-count 96` and the comma-separated values of `order92.FIELDS`. Keep `profiles/v92-strip-<bits>` as the report stem. Save `.hash` as above and `.args` as a JSON array of argument strings. Import each report with `--page raw --csv --print-units base` to `<stem>-raw.csv`.
- `python tools/order92.py export` verifies the original binary and route hashes before reconstructing the evidence. `python tools/critical92.py export` reads `profiles/v89-session.sqlite` in read-only mode and partitions the original three sweep ranges. New executables may differ in binary hash. Preserve their results separately and compare compiled kernels before attributing a difference to dispatch.

## v90 and v91 projection replay and shared gate inputs

[Q8 counter study](../docs/PROJECTION_ISSUE.md) · [Systems windows](v90-systems.csv) · [Compute counters](v90-compute.csv) · [Instruction hashes](v90-instructions.csv) · [Gate screen](../docs/SHARED_GATE.md) · [Timings](v91-strip.csv) · [Pairs](v91-summary.csv) · [Gate counters](v91-compute.csv) · [Agent analysis](../docs/AGENT_ROUNDS.md)

Use a Release SM 86 build, the original local model, v89 options and guarded preflight. Stop on failure. The three diagnostic binaries are excluded from the default build.

```powershell
cmake -S . -B build/issue90 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/issue90 --parallel 2 --target capture_q8 replay_q8
cmake -S . -B build/stage91 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/stage91 --parallel 2 --target stage_quads
```

- `tools/issue90.py capture` runs the original diagnostic binary against the private frozen v89 review. It requires the archived v85 process metadata and inputs as well as the v89 arguments, and refuses to overwrite `results/q8-samples`. For a rebuild bind fresh paths and hashes before collecting new data. Keep these private tensors, including the packed model weights, outside version control. Use `replay_q8.exe` without arguments after capture. Run Compute Sanitizer memcheck, then Nsight Compute starting at the CUDA profiler marker with 9 launches, clock control none and cache control none. The exact metrics are in `tools/issue90.py`. The replay compares every result with the original packed-input product and checks its output fence.
- `stage_quads.exe` uses `results/v64-route.bin`, whose digest equals the v89 trace. Run seeds 91 and 92 separately. For memcheck, synccheck and Nsight Compute use `stage_quads.exe 91 4` and `stage_quads.exe 91 5` separately. Capture 120 launches per format after the CUDA profiler marker with clock control none and the default cache policy. Use the metrics in `tools/stage91.py`. The measured strip includes the complete list construction, activation, projection and ranked scatter.
- Check the committed evidence without the model using `python tools/issue90.py`, `python tools/stage91.py` `python tools/known91.py` and `python tools/isa91.py` with assertions enabled. The [rebuild comparison](v91-rebuild.csv) uses the normal `spec150` and `stage_quads` targets built in `build/verify91`. The optional `export` arguments rebuild the tables from original local artifacts. The [known-input partition](v91-known.csv) uses the v89 Systems database. The [width decomposition](v91-widths.csv) uses the frozen v57 and v89 rounds and reply records. No capture or replay time is a fresh prompt result.

## v86 through v89 down projections and residual mixing

[Format study](../docs/FORMAT_DOWN.md) · [Mixer study](../docs/PACKED_NORM.md) · [v86 strips](v86-strip.csv) · [v87 processes and turns](v87-trials.csv) · [Scale reuse](v87-reuse-budget.csv) · [v88 samples](v88-norm.csv) · [v89 processes and turns](v89-trials.csv) · [Mixer timeline](v89-mixer.csv)

Start from the [v85 setup](#v83-through-v85-wider-expert-gates) through adding `--lean-reserve`, before launching any processes. Retain the preflight and guards, clock logging and the frozen inputs. Use the same binary within each series and unique labels. Stop on any failed command. Do not overlap workloads.

```powershell
cmake -S . -B build/replay89 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/replay89 --parallel 2 --target spec150 format_down packed_norm
$common.Candidate = 'build/replay89/spec150.exe'
$env:QWEN_EXE = (Resolve-Path $common.Candidate).Path
$common.QuadGate = $true
$opts += '--quad-gate'
.\tools\bench-agent.ps1 @common -Tag testnorm89 -PackNorm
.\tools\bench-agent.ps1 @common -Tag testkeep89
python tools/spec150.py testkeep89 @opts
python tools/spec150.py testnorm89 @opts --pack-norm
python tools/spec150.py testnorm89b @opts --pack-norm
python tools/spec150.py testkeep89b @opts
.\tools\bench-agent.ps1 @common -Tag testkeep89b
.\tools\bench-agent.ps1 @common -Tag testnorm89b -PackNorm
```

For v87 use fresh labels and substitute `-Q6Blocks` and `--q6-blocks` for the mixer switches. Leave folding off in both experiments. The checks tables fingerprint the original binaries. Rebuilding on another toolchain can change the machine code. Compare fresh controls.

- Run `format_down.exe` with seeds 86 and 87 separately using the frozen `results/v64-route.bin`. The two shorter invocations `format_down.exe 86 4` and `format_down.exe 86 5` select layers by **gate** format. Use them separately for memcheck and Nsight Compute (50 and 48 launches respectively after the profiler marker).
- Run `packed_norm.exe` separately with seeds 88 through 91. Use `packed_norm.exe 88 profile` for memcheck and for the 24-launch Compute capture. The [selected arm](v88-summary.csv) is 3. Full traces use Nsight Systems with a 50 ms CUDA flush interval. Exclude profiled runs from latency comparisons.
- Verify archived measurements offline with assertions enabled. Run `python tools/format86.py`, then `isa87.py`, `session87.py`, `trials87.py`, `mix87.py`, `scales87.py`, `norm88.py`, `isa89.py`, `session89.py` and `trials89.py` under `tools`. Regenerating archives requires the original local binaries, shards, trace databases, labels and private histories. `scales87.py test` checks the scale accounting on constructed inputs.

## v83 through v85 wider expert gates

[Study](../docs/QUAD_ROUTES.md) · [All stage samples](v83-strip.csv) · [Paired changes](v83-summary.csv) · [Nsight Compute](v83-compute.csv) · [First review pair](v84-trials.csv) · [Guard failures](v84-failures.csv) · [v85 attempts](v85-attempts.csv) · [Replies](v85-trials.csv) · [Checkpoint copies](v85-anchors.csv) · [Nsight Systems](v85-timeline.csv)

The [original probe](https://github.com/notmike101/qraft/commit/9a2b966bdcf89e1233db06224a9307e093de6297) and integrated build use the same selected kernels. Build `quad_routes` with the archived route file in `results/v64-route.bin`. Run seeds 83 and 84 in separate processes. For memcheck and Nsight Compute use `quad_routes.exe 83 4` and `quad_routes.exe 83 5` separately. Start capture at the CUDA profiler marker and count 140 launches each. The four-tile gate is arm 2.

Use the [v82 setup](#v81-and-v82-compact-down) through the assignment of `$opts`, including the inherited v74 settings. Stop before launching any v82 processes. Keep both guards, the original prompt files, clock logging and the frozen agent transcript. Use fresh labels for each repeat. Launch only one process at a time and stop on any failed command.

```powershell
cmake -S . -B build/replay85 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/replay85 --parallel 2 --target spec150 quad_routes
$common.Candidate = 'build/replay85/spec150.exe'
$env:QWEN_EXE = (Resolve-Path $common.Candidate).Path
$common.CompactDown = $true
$common.LeanReserve = $true
$opts += '--compact-down','--lean-reserve'
.\tools\bench-agent.ps1 @common -Tag newquad85 -QuadGate
.\tools\bench-agent.ps1 @common -Tag newkeep85
python tools/spec150.py newkeep85 @opts
python tools/spec150.py newquad85 @opts --quad-gate
python tools/spec150.py newquad85b @opts --quad-gate
python tools/spec150.py newkeep85b @opts
.\tools\bench-agent.ps1 @common -Tag newkeep85b
.\tools\bench-agent.ps1 @common -Tag newquad85b -QuadGate
```

For offline checks run `python tools/quad83.py`, then the `isa84.py`, `trials84.py`, `isa85.py`, `session85.py`, `control85.py` and `trials85.py` scripts in `tools` with assertions enabled. Export from raw files requires the local binaries, private histories, input digests, profiler databases and original labels. The v84 trials contain only one paired review. The v85 paired Systems profiles used a 50 ms CUDA flush interval. The control trace stopped after prefill at a generation guard, so `control85.py` checks the completed sweeps and records the failure. Never include profiler data in the independent-start rates. Keep failures and all v84 measurements separate from the v85 series.

## v81 and v82 compact down

[Study](../docs/COMPACT_DOWN.md) · [Stage samples](v81-strip.csv) · [Paired changes](v81-summary.csv) · [Nsight Compute](v81-compute.csv) · [Process order](v82-attempts.csv) · [All replies](v82-trials.csv) · [Nsight Systems](v82-timeline.csv) · [Reuse](v82-reuse.csv)

The v81 stage test used [this revision](https://github.com/notmike101/qraft/commit/dacf3c0e5e189f72dd3008e525492d4c7334f7c2). The integrated build shares the selected kernels with the probe. Build `compact_down` and run seeds 81 and 82 separately with the archived local route file. The profile form takes seed 81 followed by 4 or 5 for the gate type. It verifies every layout and then brackets all four strips in one capture. Use Nsight Compute with profiling disabled until CUDA starts it and a limit of 86 launches per process. Run Compute Sanitizer memcheck on each profile form separately.

For the v82 trials, use Developer PowerShell with the [v74 setup](#v74-six-chunk-expert-dispatch) through the assignment of `$opts`, before launching the v74 jobs. Use the original model files, frozen histories, clock logging, worker settings and both resource guards. Start each job with a new label. Wait for the previous process to exit before starting the next one.

```powershell
cmake -S . -B build/replay82 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/replay82 --parallel 2 --target spec150 compact_down
$common.Candidate = 'build/replay82/spec150.exe'
$common.SixChunks = $true
$common.DrainSweep = $true
$env:QWEN_EXE = (Resolve-Path $common.Candidate).Path
$env:QRAFT_CLOCK_LOG = '1'
$opts += '--six-chunks','--drain-sweep'
.\tools\bench-agent.ps1 @common -Tag newcompact82 -CompactDown
.\tools\bench-agent.ps1 @common -Tag newkeep82
python tools/spec150.py newkeep82 @opts
python tools/spec150.py newcompact82 @opts --compact-down
python tools/spec150.py newcompact82b @opts --compact-down
python tools/spec150.py newkeep82b @opts
.\tools\bench-agent.ps1 @common -Tag newkeep82b
.\tools\bench-agent.ps1 @common -Tag newcompact82b -CompactDown
```

For the published evidence run `python tools/compact81.py`, `python tools/isa82.py`, `python tools/session82.py`, `python tools/reuse82.py` and `python tools/trials82.py` with assertions enabled. These read the committed tables. The v82 Systems capture uses CUDA, NVTX, graph node tracing and both routing and draw audits. Capture and export require the local files and exact archived binaries. Recomputed hypothetical group counts require NumPy and the recorded routes. Private histories, binaries and profiler archives stay local.

## v80 large Q8 register lifetimes

[Probe](../tests/prompt_live.cuh) · [All 2,640 samples](v80-live.csv) · [Paired summaries](v80-summary.csv) · [Counters](v80-compute.csv) · [Control fingerprints](v80-instructions.csv)

Build the standalone `prompt_live` target and run seeds 80 through 83 individually. It checks every FP32 output and guard against the control for all three projections at 256 and 240 positions. Every sample includes packing and rotates four weight addresses. Each comparison takes the median of five samples within each seed and order, then reports the median percent change over eight pairs. Negative means faster. For Nsight Compute, use seed 80 followed by the tensor key and arm number. Profile four launches with profiling disabled until the probe calls CUDA. Capture all ten arms for the DeltaNet input and arm 10 for the attention input and DeltaNet output. Run `python tools/live80.py` to check the recorded results offline.

The [live-range hypothesis](../docs/OPTIMIZATION_ROADMAP.md#pull-requests-checked-after-the-v78-comparison) held tile shape, packing, FP32 operations and lane order fixed. It varied how many position vectors and output rows the inner loop consumes together, K unrolling and minimum resident blocks. Both pack and both product control kernels matched the v78 instruction hashes. All 60 candidate medians regressed. The smallest loss on the 2,048 × 12,288 input was +0.46% at 256 positions and +0.39% at 240. Arm 10 reduced registers from 167 to 128 with no local loads. In that pair, occupancy grew from 24.57% to 32.88%, long scoreboard stalls rose from 6.03% to 8.80% and active issue fell from 81.37% to 80.81%. Leave the original kernel in place. No new end-to-end timing is claimed.

## v79 injection tail

[Decision and attribution](../docs/INJECTION_TAIL.md) · [Events](v79-tail.csv) · [Compute counters](v79-compute.csv)

Build the standalone `prompt_tail` target and pass one seed at a time from 79 through 82. Each seed checks 256 and 240 positions. For the counter runs use seed 79 with `blk.0.hc_attn_down_inject.weight` and one layout number from 1 through 3. Start Nsight Compute with profiling disabled at launch and capture four launches per run, including both packs. Run `python tools/tail79.py` to validate the published grid coverage, counter records and paired results offline. All variants remain probe-only.

## v78 folded Q8

[Result and decision](../docs/FOLDED_Q8.md) · [Independent starts](v78-attempts.csv) · [Replies](v78-trials.csv) · [Nsight Systems](v78-timeline.csv) · [Nsight Compute](v78-compute.csv) · [Kernel hashes](v78-instructions.csv)

Prepare the [v74 common options](#v74-six-chunk-expert-dispatch) through the assignment of `$opts`, using the frozen v69 inputs. Stop before launching any v74 jobs. Build the new verifier and use this executable for both arms. Choose unused labels and run sequentially.

```powershell
cmake -S . -B build/replay78 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/replay78 --parallel 2 --target spec150 prompt_fold
$common.Candidate = 'build/replay78/spec150.exe'
$common.SixChunks = $true
$common.DrainSweep = $true
$env:QWEN_EXE = (Resolve-Path $common.Candidate).Path
$env:QRAFT_CLOCK_LOG = '1'
$opts += '--six-chunks','--drain-sweep'
.\tools\bench-agent.ps1 @common -Tag newfold78 -FoldQ8
.\tools\bench-agent.ps1 @common -Tag newkeep78
python tools/spec150.py newkeep78 @opts
python tools/spec150.py newfold78 @opts --fold-q8
python tools/spec150.py newfold78b @opts --fold-q8
python tools/spec150.py newkeep78b @opts
.\tools\bench-agent.ps1 @common -Tag newkeep78b
.\tools\bench-agent.ps1 @common -Tag newfold78b -FoldQ8
```

For the published evidence, run `python tools/fold77.py`, `python tools/isa78.py`, `python tools/counters78.py`, `python tools/session78.py` and `python tools/trials78.py` with assertions enabled. These read the committed tables. Capture and export modes depend on local fingerprints, frozen inputs and archived executables or traces. The Compute samples used the v77 probe with seed 77, the residual up key and arm 3, then shared down and arm 2, profiling four launches per process. The separate Systems run used CUDA and NVTX with graph node tracing on all four review turns.

## v77 Q8 reduction checkpoint

[Raw CUDA event samples](v77-fold.csv) · [Probe](../tests/prompt_fold.cuh) · [Lane permutation](../src/folded_prompt.cuh) · [Offline check](../tools/fold77.py)

This is a standalone experiment. The new layout flips position bits during input packing so that the first XOR reduction stages can exchange register values directly. Arm 0 uses the original dispatch. Arms 1–4 permute one through four bits, and 5–6 change tile or loop settings. Build the `prompt_fold` target and pass seeds 77 through 80 separately. The recorded run checked FP32 output bytes and guards before timing each shape. Each of the 4,480 samples includes packing and rotates four weight addresses. `python tools/fold77.py` checks the lane pairings and reports the median paired percent change against arm 0, with five passes per seed and order. Negative values mean a faster projection.

Arm 3 reduced the isolated 256-input residual up projection time by 7.37% at 256 positions and 7.80% at 240. It regressed the large DeltaNet input projection by 1.66% and 1.49%. Arm 2 reduced the isolated shared down projection time by 5.11% at 1,536 positions. The [v78 comparison](#v78-folded-q8) tested these two shapes and checked the machine code after extracting the common accumulation into `zipProducts`.

## v76 sweep lifetimes

[Lifetime proof and results](../docs/SWEEP_LIFETIMES.md) · [Independent allocation screen](v76-capacity.csv) · [Starts](v76-attempts.csv) · [Full timings](v76-trials.csv) · [Graph retirement](v76-settings.csv)

Use the [v74 setup](#v74-six-chunk-expert-dispatch) with its `$common` and `$opts` variables before any v74 timing commands. Keep `--six-chunks`, `--fused-panel`, `--four-chunks` and `--retire-prefill` on in every invocation. The only difference between arms is `--drain-sweep`. Run commands sequentially with fresh labels.

```powershell
cmake -S . -B build/replay76 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/replay76 --parallel 2 --target spec150 verify
ctest --test-dir build/replay76 -R '^verify$' --output-on-failure
$common.Candidate = 'build/replay76/spec150.exe'
$common.SixChunks = $true
$env:QWEN_EXE = (Resolve-Path $common.Candidate).Path
$env:QRAFT_CLOCK_LOG = '1'
$opts += '--six-chunks'
.\tools\bench-agent.ps1 @common -Tag newdrain76 -DrainSweep
.\tools\bench-agent.ps1 @common -Tag newkeep76
python tools/spec150.py newkeep76 @opts
python tools/spec150.py newdrain76 @opts --drain-sweep
python tools/spec150.py newdrain76b @opts --drain-sweep
python tools/spec150.py newkeep76b @opts
.\tools\bench-agent.ps1 @common -Tag newkeep76b
.\tools\bench-agent.ps1 @common -Tag newdrain76b -DrainSweep
```

- Run `python tools/sweep76.py` to reproduce the storage and lifetime calculation. The native `verify` test checks the planner from 0 through 1,024 remaining chunks, every possible split after the early layers and three permanent capacity settings.
- Run `python tools/session76.py` to check the [trace fingerprints](v76-checks.csv), [draw differences](v76-audit.csv), [three sweeps](v76-sweeps.csv), [grids](v76-shapes.csv), [interval accounting](v76-timeline.csv), [time windows](v76-periods.csv), [Q8 projections](v76-products.csv), [target ranges](v76-targets.csv) and [verification](v76-verification.csv). The separate Nsight Systems capture uses the frozen v74 six-chunk input and the added switch. It checks explicit copy counts, bytes and route order. The [overlap table](v76-overlap.csv) separates each copy by ordinal, size and exposed time. Run `python tools/overlap76.py` and `python tools/isa76.py` for this check and the [instruction fingerprints](v76-instructions.csv).
- Run `python tools/trials76.py` to audit [all target rounds](v76-rounds.csv), [sweep boundaries](v76-chunks.csv), [follow-up waits](v76-waits.csv), [resource use](v76-hardware.csv), [clock data](v76-clocks.csv), [clock summaries](v76-clock-summary.csv), [thermal readings](v76-thermal.csv) and [board energy](v76-power.csv). The no-argument audits use only published data. Recapturing and regenerating the tables requires the original private archives.

The separate [MTP budget calculation](../docs/MTP_BUDGET.md) uses only the published round prices and single-row head timings. Run `python tools/mtp76.py` for the [60 cost estimates](v76-mtp.csv). No native MTP performance was measured.

## v74 six-chunk expert dispatch

[Study and memory layout](../docs/SIX_CHUNKS.md) · [Implementation](https://github.com/notmike101/qraft/commit/788a53f0d8c3c0d21833be639d68b660c824a965) · [Order](v74-attempts.csv) · [Per-request records](v74-trials.csv) · [Graph lifetime](v74-settings.csv)

Use Developer PowerShell, the [v69 frozen inputs and `$common` options](#v69-four-chunk-expert-dispatch), and the same two shards and DFlash2 checkpoint. Run one standalone process at a time. Keep the six fixed seeds, all four review turns, eight host workers and memory floors in both arms. Each label below starts with empty state. Choose new labels if reusing a machine. The study ran the review pair, both fixed pairs in opposite orders and the reversed review pair.

```powershell
cmake -S . -B build/replay74 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/replay74 --parallel 2 --target spec150 group_span prompt_grid
$common.Candidate = 'build/replay74/spec150.exe'
$common.FourChunks = $true
$common.FusedPanel = $true
$common.RetirePrefill = $true
$env:QWEN_EXE = (Resolve-Path $common.Candidate).Path
$env:QRAFT_CLOCK_LOG = '1'
$opts = @(Get-Content benchmarks/v69-fixed.args) + '--four-chunks' + '--fused-panel' + '--retire-prefill'
.\tools\bench-agent.ps1 @common -Tag newsix74 -SixChunks
.\tools\bench-agent.ps1 @common -Tag newfour74
python tools/spec150.py newfour74 @opts
python tools/spec150.py newsix74 @opts --six-chunks
python tools/spec150.py newsix74b @opts --six-chunks
python tools/spec150.py newfour74b @opts
.\tools\bench-agent.ps1 @common -Tag newfour74b
.\tools\bench-agent.ps1 @common -Tag newsix74b -SixChunks
```

- [Widths](v74-rounds.csv), [prompt progress](v74-chunks.csv), [first-token waits](v74-waits.csv), [resource samples](v74-hardware.csv), [clock readings](v74-clocks.csv), [summaries](v74-clock-summary.csv), [thermal windows](v74-thermal.csv) and [sampled board energy](v74-power.csv) come from the unprofiled processes. Run `python tools/trials74.py` to check them.
- For the separate Nsight Systems capture, [engine, route and draw fingerprints](v74-checks.csv), [draw comparisons](v74-audit.csv), [sweeps](v74-sweeps.csv), [grids](v74-shapes.csv), [targets](v74-targets.csv) and [kernel times](v74-verification.csv) use the same inputs and outputs. Run `python tools/session74.py`. Run `python tools/narrow74.py` for [logical weight bandwidth](v74-narrow.csv) and `python tools/account74.py` for [disjoint durations](v74-timeline.csv), [ten-second samples](v74-periods.csv) and [dense shapes](v74-products.csv).
- Rebuild `group_span` with the new engine and use the [strip profile commands](#v73-delayed-expert-tails). Run Compute Sanitizer with `--tool memcheck` on each format separately. Run `python tools/isa74.py` for [instruction checks](v74-instructions.csv) and `python tools/counters74.py` for [Nsight Compute counters](v74-compute.csv).
- The checks without arguments run from the published tables. The scripts' `capture` and `export` modes require the original local archives, exact binary fingerprints and available tooling. Keep profiler and unprofiled processes separate.

## v75 Q8 grid geometry

[Results](../docs/SIX_CHUNKS.md#v75-q8-launch-geometry) · [CUDA event samples](v75-grid.csv) · [Paired changes](v75-summary.csv) · [Nsight Compute](v75-compute.csv)

Use the `prompt_grid` target from the preceding build. It is an isolated experiment. Run `.\build\replay74\prompt_grid.exe 70`, then repeat with seeds 71, 72 and 73. For each of `blk.0.attn_qkv_gate.weight`, `blk.3.attn_q.weight` and `blk.0.ssm_out.weight`, profile arguments `71 <tensor> 2` with `--profile-from-start off --clock-control none` and [the projection counters](../tools/zip60.py). Run `python tools/grid75.py` for the CPU audit.

## v73 delayed expert tails

[Design and measurements](../docs/PREFILL_GRAPHS.md#can-six-chunks-fit-without-another-transfer-sweep) · [Equal-length strips](v73-strip.csv) · [Paired medians](v73-strip-summary.csv) · [Code identities](v73-projections.csv) · [Nsight Compute counters](v73-compute.csv)

The `group_span` target is an isolated CUDA test. It has no CLI inference switch. Use the checked two GGUF shards and the local `results/v64-route.bin` archive matching the [v71 route fingerprint](v71-checks.csv). Each seed compares three windows of 1,024 positions with two of 1,536. All use the same 3,072 input vectors and routes. The comparison records every pass. A negative pass denotes a correctness-only boundary test.

```powershell
cmake -S . -B build/replay73 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/replay73 --parallel 2 --target group_span fusion_window spec150
.\build\replay73\group_span.exe 73
.\build\replay73\group_span.exe 74
```

For the separate counter captures, pass `73 4` or `73 5` with Nsight Compute's `--profile-from-start off --clock-control none` and the [same metrics](../tools/zip60.py) as the v71 expert probe. Run `python tools/strip73.py` for the offline checks. The export reads the archived route trace, timing files, profiler output and CUDA binaries.

## v72 prefill graph lifetime

[Source for this experiment](https://github.com/notmike101/qraft/commit/4f8ecb49d1e289e4cb61e801bea142fad6285b1e) · [Decision](../docs/PREFILL_GRAPHS.md) · [Process order](v72-attempts.csv) · [Timing and free VRAM](v72-trials.csv)

Use the [v71 setup](#v71-activated-expert-panels) with the same v69 fixed arguments, 26,624-row draft and full target vocabulary. Use a separate build directory for the new executable. Keep both four-chunk scheduling and fusion on. These names illustrate the two orders. As usual, replace the labels for new runs. Each process starts fresh and runs seeds 16 through 21. Run one at a time.

```powershell
cmake -S . -B build/replay72 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/replay72 --parallel 2 --target spec150
$env:QWEN_EXE = (Resolve-Path build/replay72/spec150.exe).Path
$env:QRAFT_CLOCK_LOG = '1'
$opts = @(Get-Content benchmarks/v69-fixed.args) + '--four-chunks' + '--fused-panel'
python tools/spec150.py newretire72 @opts --retire-prefill
python tools/spec150.py newkeep72 @opts
python tools/spec150.py newkeep72b @opts
python tools/spec150.py newretire72b @opts --retire-prefill
```

Run `python tools/retire72.py` to audit the published rows, [clock samples](v72-clocks.csv), [event summaries](v72-clock-summary.csv), [hardware](v72-hardware.csv), [width costs](v72-rounds.csv) and [chunk boundaries](v72-chunks.csv). Compare the two free-memory readings at destruction with the later free memory at **every** reply. The [capacity](v72-capacity.csv) and [route count](v72-six.csv) screen uses the archived full review router trace. Run `python tools/window72.py` to check that arithmetic without the private trace.

## v71 activated expert panels

[CUDA implementation](https://github.com/notmike101/qraft/commit/ede65efb7a0d7d1de87bb3acc85d6ce50043d56a) · [Study](../docs/FUSED_PANEL.md) · [All measured requests](v71-trials.csv) · [Start times](v71-attempts.csv) · [Settings](v71-settings.csv)

Use a four-chunk control for both workloads. Keep `--q8-pairs` and `--eight-heads` off. The candidate adds `--fused-panel`. It needs `--four-chunks` and all its prerequisites. Leave the eight host workers and the 640 MiB device and 16 GiB host minimums unchanged. All checked-in tables can be audited on a CPU with Python assertions enabled.

```powershell
python tools/fusion71.py
python tools/span71.py
python tools/session71.py
python tools/timeline71.py
python tools/trials71.py
python tools/thermal71.py
python tools/sibling71.py
```

- [Paired CUDA samples](v71-fusion.csv), [aggregates](v71-fusion-summary.csv), [Nsight Compute](v71-compute.csv) and [instruction hashes](v71-instructions.csv) cover the activation experiment. The probe reads local `results/v64-route.bin` from the [paired route experiment](#v64-paired-expert-routes). Use seeds 71 and 72. A pass of −1 indicates correctness checks only. The profile arguments are `71 4 3` and `71 5 3`.
- [Q8 samples](v71-span.csv), [aggregates](v71-span-summary.csv) and [counters](v71-span-compute.csv) cover longer position spans. Use seeds 70–73. The profile arguments are `71 blk.0.attn_qkv_gate.weight 4`.
- [Trace identities](v71-checks.csv), [target draws](v71-audit.csv), [prompt sweeps](v71-sweeps.csv), [grids](v71-shapes.csv), [disjoint intervals](v71-timeline.csv), [Q8 products](v71-products.csv), [target ranges](v71-targets.csv) and [verification time](v71-verification.csv) use a separate Nsight Systems capture and its archived control.
- The unprofiled processes have [width costs](v71-rounds.csv), [prompt checkpoints](v71-chunks.csv), [resource use](v71-hardware.csv), [waits](v71-waits.csv), [clock samples](v71-clocks.csv) and [summaries](v71-clock-summary.csv). Compare the [unprofiled clock windows](v71-thermal.csv) and [profiled kernels](v71-periods.csv) separately. The [integrated clock and board energy samples](v71-power.csv) include only the time between polls during prefill.
- The [start order](v71-attempts.csv) includes a [stopped control and its fresh retry](v71-exclusions.csv). Retain failed starts. Never decrease the guard to finish a run.
- The [second-candidate replay](v71-sibling.csv) uses frozen offline draft choices. Its [cost estimates](v71-sibling-cost.csv) apply measured widths from v69 and v71 to those choices.

To run new measurements, use Developer PowerShell and the [v69 instructions](#v69-four-chunk-expert-dispatch) for the frozen inputs and the `$common` hashtable. Use fresh labels on every invocation and wait for each process to exit. Run one pair of each case and repeat with the order reversed. The commands below give one order. Rebuild in a new directory to preserve existing binary archives. The analysis scripts' `export` modes target the original local evidence.

```powershell
cmake -S . -B build/replay71 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/replay71 --parallel 2 --target spec150 fusion_window prompt_span
$common.Candidate = 'build/replay71/spec150.exe'
$common.FourChunks = $true
$env:QWEN_EXE = (Resolve-Path $common.Candidate).Path
$env:QRAFT_CLOCK_LOG = '1'
$opts = @(Get-Content benchmarks/v69-fixed.args) + '--four-chunks'
.\tools\bench-agent.ps1 @common -Tag newpanel71 -FusedPanel
.\tools\bench-agent.ps1 @common -Tag newbase71
python tools/spec150.py newfixedbase71 @opts
python tools/spec150.py newfixedpanel71 @opts --fused-panel
```

### Tensor Core rate on the stock driver

The [scope and interpretation](../docs/TENSOR_RATE.md) distinguish the model's main prefill from DFlash2. Run `python tools/tensor71.py` to audit the [static instruction mix](v71-math.csv), [live draft windows](v71-tensor-time.csv) and [profiled shapes](v71-tensor-compute.csv). The latter came from an independent probe. It uses seeded inputs and the actual grid sizes. The captured verifier and probe hashes are in the script. Use a clean Release tree and Nsight Compute on the stock driver. This example collects only the three main counters on a free GPU.

```powershell
cmake --build build/replay71 --parallel 2 --target draft_mma
$metrics = 'gpu__time_duration.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed'
ncu.bat --clock-control none --kernel-name-base function --kernel-name draftTile --metrics $metrics --export profiles/new-tensor build/replay71/draft_mma.exe --engine-shapes
```

To collect the other columns, add the metrics named in `COUNTERS` in [zip60.py](../tools/zip60.py). Compare counters by shape and block size. Session totals require the NVTX draft ranges. Including diagnostic replay work would inflate the live cost.

## v70 Q8 loads and paired expert outputs

[Independent experiments](../docs/PAIRED_LOADS.md) based on work in Basalt and Basalt-Ampere. These targets run isolated CUDA probes. The verifier offers an opt-in projection switch for one arm. The ordinary CLI and verifier defaults retain their previous behavior. Check [all Q8 records](v70-words.csv), [Q8 comparisons](v70-words-summary.csv), [all expert records](v70-joint.csv), [expert comparisons](v70-joint-summary.csv) and [Nsight Compute counters](v70-compute.csv) using `python tools/basalt70.py`.

The new probes require an idle SM 86 target, at least 23,000 MiB free for preflight and the same local files used for v69, including the frozen route sample for `joint_window`. Run from the repository root. Each probe takes a seed. Extra arguments select a single matrix or weight format and an arm, execute the exact checks, then mark the control and the candidate region for profiling.

```powershell
cmake -S . -B build/basalt70 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/basalt70 --parallel 2 --target pair_words joint_window
.\build\basalt70\pair_words.exe 70
.\build\basalt70\pair_words.exe 71
.\build\basalt70\joint_window.exe 70
.\build\basalt70\joint_window.exe 71
.\build\basalt70\pair_words.exe 72
.\build\basalt70\pair_words.exe 73
compute-sanitizer --tool memcheck --error-exitcode 92 .\build\basalt70\pair_words.exe 70 blk.0.attn_qkv_gate.weight 4
compute-sanitizer --tool memcheck --error-exitcode 92 .\build\basalt70\joint_window.exe 70 4 3
compute-sanitizer --tool memcheck --error-exitcode 92 .\build\basalt70\joint_window.exe 70 5 3
```

Use Nsight Compute with `--clock-control none --profile-from-start off` and the metrics in [COUNTERS](../tools/zip60.py). The [profile list](../tools/basalt70.py) names both implementations and all tested arms. Include all marked launches. Q8 uses four including two panel preparations. Joint arm 3 uses 16 launches for Q4_K and 18 for Q5_K. Joint arm 5 requires one more for the two short products. Keep profiler time separate from the CUDA events and the full-session comparison below.

### Wheel mirror incident

This additional evaluation is separate from development. The [fixture](../tools/wheels_case.py) reads an existing pip 26.1.2 installation, including its vendored libraries, without fetching dependencies. The [manifest](v70-incident-files.csv) records the 79 unique file contents by hash and local package path. Source text, commands generated by the model and transcripts stay local. The adapter previews two expression edits with Python's AST and never executes generated code. The [test](../tests/wheels_case_test.py) independently checks expected rows with pip's parser.

Run the following from a fresh shell. Use all three arms in opposite orders. Freeze just the investigation before any reply. Reuse that label for all six starts. Count-only prints 195,806 prompt tokens and a capacity of 204,032 with this installation. The timed replays tokenize and evaluate the entire opening again. Each of the six replies has a 768-token ceiling.

```powershell
cmake -S . -B build/loads70 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/loads70 --parallel 2 --target spec150 qwen
python tests/wheels_case_test.py
$common = @{
    Case='wheels'; Candidate='build/loads70/spec150.exe'; SourceRanks='benchmarks/python314.ids'
    DraftRows=26624; WidthMs='8,9.25,11.25,13,15.5,17.75'; MarginalRate=250
    RotateState=$true; FutureKV=$true; PleRows=$true; MixRows=$true
    QueueReplay=$true; LaneSelector=$true; DirectJournal=$true; PrimeGraphs=$true
    ShortGate=$true; VectorGate=$true; SplitPages=$true; PackMix=$true
    PackOutput=$true; WarpCombine=$true; Frozen=$true
    ProtectedExperts=0; ShapeQ8=$true
    WideQ4=$true; DrawWeight=0.5; ZipQ8=$true; ZipDown=$true; TailSkip=$true
    ResidualQ8=$true; NarrowQ8=$true; PairRoutes=$true; RouteWindow=$true
    GroupDelta=$true; HostOverlap=$true
}
$env:QRAFT_CLOCK_LOG='1'

.\tools\bench-agent.ps1 @common -Tag newcount69 -Count
$common.HistoryLabel='agent68-wheels-newcount69'
.\tools\bench-agent.ps1 @common -Tag newcontrol70
.\tools\bench-agent.ps1 @common -Tag newgroup70 -FourChunks
.\tools\bench-agent.ps1 @common -Tag newpairs70 -FourChunks -Q8Pairs
.\tools\bench-agent.ps1 @common -Tag newpairs70b -FourChunks -Q8Pairs
.\tools\bench-agent.ps1 @common -Tag newgroup70b -FourChunks
.\tools\bench-agent.ps1 @common -Tag newcontrol70b
Remove-Item Env:QRAFT_CLOCK_LOG
```

The native option `--q8-pairs` requires `--zip-q8`. It selects the original weight layout and groups the reads in the two 2,048-input projections during fresh prefill. Keep the 4,096-input projection and other arithmetic unchanged. The [history audit](../tools/mirror70.py) checks the prompt, tool feedback, model answers, binary, DLLs and launch options from the local archive. Run `python tools/mirror70.py` without arguments to check the public [incident results](v70-incident.csv), [hardware summaries](v70-incident-hardware.csv), [width costs](v70-incident-rounds.csv) and [prefill positions](v70-incident-chunks.csv). The [machine code table](v70-instructions.csv) compares the existing v69 CUDA kernels and the selected arm against the new verifier build.

The separate output check uses the original v57 agent executable and its recorded configuration. Confirm that its SHA-256 matches the [v57 comparison](v70-reference.csv). With the frozen wheels opening and label from above, start from v57 options, including the original 96 protected experts per layer. Only the input path, six replies and the per-reply ceiling change from v57's four-turn investigation. The archived checker uses the original private inputs and binary. Run `python tools/reference70.py` to compare the public IDs and hashes.

```powershell
$common = @{
    Case='wheels'; Candidate=(Get-Content results/agent57-cache-packed/identity.json -Raw|ConvertFrom-Json).args[0]; SourceRanks='benchmarks/python314.ids'
    DraftRows=26624; WidthMs='8,9.25,11.25,13,15.5,17.75'; MarginalRate=250
    RotateState=$true; FutureKV=$true; PleRows=$true; MixRows=$true
    QueueReplay=$true; LaneSelector=$true; DirectJournal=$true; PrimeGraphs=$true
    ShortGate=$true; VectorGate=$true; SplitPages=$true; PackMix=$true
    PackOutput=$true; WarpCombine=$true; Frozen=$true
    HistoryLabel='agent68-wheels-newcount69'; ProtectedExperts=96
}
$env:QRAFT_CLOCK_LOG='1'
if ((Get-FileHash $common.Candidate).Hash -ne '99b717d6c6522286a5188feffdcf55c8eac193c1528d3269dca192c402a977a9') { throw 'Different archived binary' }
.\tools\bench-agent.ps1 @common -Tag newanchor70
Remove-Item Env:QRAFT_CLOCK_LOG
```

## v69 four-chunk expert dispatch

[Engine and probes](https://github.com/notmike101/qraft/commit/f7f92b8dab88456ec7eb241938619f23ccaa6391) · [Study](../docs/FOUR_CHUNKS.md) · [Complete timing rows](v69-trials.csv) · [Process order](v69-attempts.csv) · [Independent incident](v70-incident.csv)

The verifier accepts `--four-chunks` with `--route-window`. This groups only the independent FFN work at 1,024 positions. The original attention chunks remain 256 tokens. Use the same [worker and memory constraints](#v68-host-packing-and-transfer-overlap) in both arms. The ordinary CLI and the qualified v57 setup stay unchanged.

To check the archived results without a GPU, leave Python assertions enabled and run the following from the repository root.

```powershell
python tools/window69.py
python tools/session69.py
python tools/trials69.py
python tools/thermal69.py
python tools/calibration69.py
```

- [Warp trials](v69-warp.csv), [group trials](v69-group.csv), [summary](v69-summary.csv), [down correctness](v69-down.csv) and [Nsight Compute](v69-compute.csv) cover both Q4_K and Q5_K projections. The gate probes read the local `results/v64-route.bin` described under [paired routes](#v64-paired-expert-routes). Run `warp_gate` and `super_window` with seeds 69 and 70 and `large_down` with seed 69.
- [Checksums](v69-checks.csv), [proposal parity](v69-audit.csv), [sweeps](v69-sweeps.csv), [grid shapes](v69-shapes.csv), [logical matrix dimensions](v69-products.csv), [target ranges](v69-targets.csv) and [verification intervals](v69-verification.csv) use a separate Nsight Systems capture.
- [Settings](v69-settings.csv), [width costs](v69-rounds.csv), [prefill segments](v69-chunks.csv), [hardware](v69-hardware.csv), [request waits](v69-waits.csv), [clocks](v69-clocks.csv) and [phase summaries](v69-clock-summary.csv) use the eight unprofiled processes. Compare [early and late clocks](v69-thermal.csv) with [separate kernel samples](v69-periods.csv). The [offline decisions](v69-calibration.csv) and [price sensitivity](v69-prices.csv) use historical inputs only.

For a new comparison, use a fresh Developer PowerShell with the [model files](#model-files), published vocabulary ranking and local `agent57-cache-packed` input history. The [fixed arguments](v69-fixed.args) omit the prompt inserted by `spec150.py`. Use a new label on each run, leave other model processes stopped, and wait for enough free RAM and device memory before each launch. Commands with `export` in the analysis scripts require the original private run archives.

```powershell
cmake -S . -B build/route69 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/route69 --parallel 2 --target spec150 warp_gate super_window large_down host_budget verify draw_policy host_workers selector_test sparse
ctest --test-dir build/route69 -R '^(verify|host_budget|host_workers|selector_test|draw_policy|sparse)$' --output-on-failure
$common = @{
    Case='cache'; Candidate='build/route69/spec150.exe'; SourceRanks='benchmarks/python314.ids'
    DraftRows=26624; WidthMs='8,9.25,11.25,13,15.5,17.75'; MarginalRate=250
    RotateState=$true; FutureKV=$true; PleRows=$true; MixRows=$true
    QueueReplay=$true; LaneSelector=$true; DirectJournal=$true; PrimeGraphs=$true
    ShortGate=$true; VectorGate=$true; SplitPages=$true; PackMix=$true
    PackOutput=$true; WarpCombine=$true; Frozen=$true
    HistoryLabel='agent57-cache-packed'; ProtectedExperts=0; ShapeQ8=$true
    WideQ4=$true; DrawWeight=0.5; ZipQ8=$true; ZipDown=$true; TailSkip=$true
    ResidualQ8=$true; NarrowQ8=$true; PairRoutes=$true; RouteWindow=$true
    GroupDelta=$true; HostOverlap=$true
}
$env:QRAFT_CLOCK_LOG='1'
$env:QWEN_EXE = (Resolve-Path $common.Candidate).Path
$opts = @(Get-Content benchmarks/v69-fixed.args)
.\tools\bench-agent.ps1 @common -Tag newfour69 -FourChunks
.\tools\bench-agent.ps1 @common -Tag newbase69
python tools/spec150.py new-base69 @opts
python tools/spec150.py new-four69 @opts --four-chunks
python tools/spec150.py new-four69b @opts --four-chunks
python tools/spec150.py new-base69b @opts
.\tools\bench-agent.ps1 @common -Tag newbase69b
.\tools\bench-agent.ps1 @common -Tag newfour69b -FourChunks
```

## v68 host packing and transfer overlap

[Implementation](https://github.com/notmike101/qraft/commit/c68715fa2716d9e86da3bd8ece03385aec1a9988) · [Results and controls](../docs/HOST_OVERLAP.md) · [Performance targets](../docs/PERFORMANCE_GOAL.md)

The standalone verifier supports these optional resource settings. Sizes are whole MiB. Memory settings are minimum free capacity checked at specific points. They do not reserve physical memory from other applications.

| Native flag | Agent PowerShell parameter | Default in this comparison | Meaning |
| --- | --- | ---: | --- |
| `--host-workers` | `-HostWorkers` | 8 | Use 1–20 worker threads for loading, CPU layout conversion and prompt row gathering. |
| `--min-free-vram-mib` | `-MinFreeVramMiB` | 640 | Minimum CUDA memory remaining after setup, after the first verification round of each reply and at reply end. Larger values also affect layer placement and padding. |
| `--min-free-ram-mib` | `-MinFreeRamMiB` | 16,384 | Leave this much physical RAM above expert backing and KV requirements when sizing host storage. Check free RAM again after setup and each reply. |
| `--host-overlap` | `-HostOverlap` | Off | Submit resident planes first and begin the first expert bank transfer before CPU input gathering. Requires parallel host packing and a fresh future-KV sweep. |

Keep the existing pre-launch requirement of an idle GPU with at least 23,000 MiB free. Stronger limits can change capacity and performance or reject a run. Check the logs before comparing settings. The frozen comparison keeps the CPU team, memory floors, context, weights and all decode options identical.

Recheck the tracked tables offline with assertions enabled.

```powershell
python tools/stage68.py
python tools/session68.py
python tools/trials68.py
python tools/clocks68.py
python tools/gaps68.py
python tools/resume68.py
```

[Loader trials](v68-stage.csv) cover worker counts and placement orders. [Profiler setup](v68-setup.csv) and [copy timing](v68-overlap.csv) are independent of these unprofiled runs. The full diagnostic also records [file hashes](v68-checks.csv), [draws](v68-audit.csv), [sweeps](v68-sweeps.csv), [shapes](v68-shapes.csv), [target steps](v68-targets.csv) and [verification](v68-verification.csv). The integrated trials track [starts](v68-attempts.csv), [limits](v68-settings.csv), [replies](v68-trials.csv), [chunk timing](v68-chunks.csv), [widths](v68-rounds.csv), [follow-up waits](v68-waits.csv) and [resources](v68-hardware.csv). Keep raw inputs and output histories on the workstation.

Use an x64 developer shell. Apply the setup assignments through [v67](#v67-eight-head-sparse-attention) for `$common` and `$opts` including `--group-delta`, skipping all prior launches. Use fresh labels. Run the GPU checks, loading probes and model processes one at a time.

```powershell
cmake -S . -B build/host68 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/host68 --parallel 2 --target spec150 host_stage host_budget verify draw_policy host_workers selector_test sparse
ctest --test-dir build/host68 -R '^(verify|host_budget|host_workers|selector_test|draw_policy|sparse)$' --output-on-failure
.\build\host68\host_stage.exe 8 13 0
.\build\host68\host_stage.exe 8 13 1
$common.Candidate = 'build/host68/spec150.exe'
$env:QWEN_EXE = (Resolve-Path $common.Candidate).Path
$env:QRAFT_CLOCK_LOG = '1'
python tools/spec150.py new-base68 @opts
python tools/spec150.py new-overlap68 @opts --host-overlap
.\tools\bench-agent.ps1 @common -Tag newoverlap68 -HostOverlap
.\tools\bench-agent.ps1 @common -Tag newbase68
.\tools\bench-agent.ps1 @common -Tag newbase68b
.\tools\bench-agent.ps1 @common -Tag newoverlap68b -HostOverlap
python tools/spec150.py new-overlap68b @opts --host-overlap
python tools/spec150.py new-base68b @opts
Remove-Item Env:QRAFT_CLOCK_LOG
```

The two `host_stage` examples use eight workers, 13 host layers and both load orders. For the complete order see `PLAN` in [the probe checker](../tools/stage68.py). Timing stops before the independent layout and device readback check. The probe omits generation, tokenizer, prompt, draft and graph storage. The archive export commands are tied to the original local binaries and captures.

[Clock and idle investigation](../docs/DEVICE_CLOCKS.md) covers the [500 ms samples](v68-clocks.csv), [phase summaries](v68-clock-summary.csv), [submission and copy times](v68-uploads.csv), [gaps between activities](v68-gaps.csv), [delayed tool windows](v68-pauses.csv) and [resumed replies](v68-resumes.csv). The optional clock logger requires support for NVIDIA clock event counters. Leave the environment variable unset on a device without these counters. Use a fresh shell for the example so the cleanup affects only this run. Deliberate tool delays are always outside the standard timing comparison.

## v67 eight-head sparse attention

See the [engine change](https://github.com/notmike101/qraft/commit/6b1f7241f4e2f6f9960872a440dd537618d5397c) and [review measurements](../docs/EIGHT_HEADS.md). Recheck the tracked files offline with assertions enabled.

```powershell
python tools/edges67.py
python tools/session67.py
python tools/trials67.py
```

The [edge cases](v67-edges.csv) compare each stored softmax maximum, denominator and partial weighted value plus the outputs for four combine modes. [Nsight Compute](v67-edge-compute.csv) records the two actual kernel specializations on generated inputs. Separate [Nsight Systems traces](v67-sweeps.csv) supply the [shapes](v67-shapes.csv), [target steps](v67-targets.csv), [kernel overlap](v67-verification.csv), [draw comparisons](v67-audit.csv) and [hashes](v67-checks.csv).

The performance comparison uses [all starts](v67-attempts.csv), [incomplete runs](v67-exclusions.csv), [request timings](v67-trials.csv), [prompt progress](v67-chunks.csv), [verification widths](v67-rounds.csv), [tool feedback](v67-waits.csv) and [hardware samples](v67-hardware.csv). It excludes instrumentation. All four turns of the review use frozen tool inputs and the original stop rules.

Use an x64 developer shell. Set up the local checkpoint, draft, prompts, tools, `$common` and `$opts` through [v66](#v66-recurrent-prefill) including `--route-window`. Skip the previous launches. Use unique labels and a single idle GPU with at least 23,000 MiB free before each start.

```powershell
cmake -S . -B build/split67 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/split67 --parallel 2 --target spec150 edge_attention sparse full_heads verify draw_policy host_workers selector_test
ctest --test-dir build/split67 -R '^(verify|draw_policy|host_workers|selector_test|sparse)$' --output-on-failure
.\build\split67\edge_attention.exe 67
.\build\split67\edge_attention.exe 68
compute-sanitizer --tool memcheck --error-exitcode 3 .\build\split67\edge_attention.exe 67 --boundaries
$common.Candidate = 'build/split67/spec150.exe'
$common.GroupDelta = $true
$env:QWEN_EXE = (Resolve-Path $common.Candidate).Path
$opts += '--group-delta'
.\tools\bench-agent.ps1 @common -Tag newbase67
.\tools\bench-agent.ps1 @common -Tag newheads67 -EightHeads
python tools/spec150.py new-heads67 @opts --eight-heads
python tools/spec150.py new-base67 @opts
python tools/spec150.py new-base67b @opts
python tools/spec150.py new-heads67b @opts --eight-heads
.\tools\bench-agent.ps1 @common -Tag newheads67b -EightHeads
.\tools\bench-agent.ps1 @common -Tag newbase67b
```

To isolate the attention counters, profile the final two launches with `ncu --profile-from-start off --launch-count 2` and append `256` or `2` to the seed on the edge test. The archive export and trace capture commands in the three Python tools require the pinned local files and binary hashes. Preserve each original run.

## v66 recurrent prefill

See the [two-row update study](../docs/RECURRENT_PREFILL.md), [engine changes](https://github.com/notmike101/qraft/commit/c9116e95565c83f755e8adee4305809d0bbc61f6) and [goals](../docs/PERFORMANCE_GOAL.md). To check the public data with Python on a CPU, run these from the checkout root.

```powershell
python tools/trials66.py
python tools/session66.py
python tools/heads66.py
```

- [Independent starts](v66-attempts.csv), [turns](v66-trials.csv), [chunk times](v66-chunks.csv), [widths](v66-rounds.csv), [tool inputs](v66-waits.csv) and [hardware](v66-hardware.csv) record the unprofiled comparison. The logs and original history stay on the workstation.
- A separate Nsight Systems capture supplies [artifact hashes](v66-checks.csv), [sampler differences](v66-audit.csv), [launches](v66-shapes.csv), [sweep timing](v66-sweeps.csv), [individual target steps](v66-targets.csv) and [verification overlap](v66-verification.csv).
- [Eight-head timings](v66-heads.csv), [paired changes](v66-heads-summary.csv) and [Nsight Compute counters](v66-heads-compute.csv) use a standalone executable. They measure the 32 complete splits only.

Use an x64 developer shell and an idle RTX 3090 with at least 23,000 MiB free before each process. Set `$common` and `$opts` using the setup assignments through [v65](#v65-two-chunk-expert-groups), including `--pair-routes`. Skip the earlier launches and substitute the new executable. Use the same local model, draft, frozen histories, tool results and fixed prompt with unused labels. The engine processes the entire prompt at each independent start.

```powershell
cmake -S . -B build/delta66 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/delta66 --parallel 2 --target spec150 delta_group verify draw_policy host_workers selector_test
ctest --test-dir build/delta66 -R '^(verify|draw_policy|host_workers|selector_test)$' --output-on-failure
.\build\delta66\delta_group.exe 66
$common.Candidate = 'build/delta66/spec150.exe'
$common.RouteWindow = $true
$env:QWEN_EXE = (Resolve-Path $common.Candidate).Path
$opts += '--route-window'
python tools/spec150.py new-base66 @opts
python tools/spec150.py new-group66 @opts --group-delta
.\tools\bench-agent.ps1 @common -Tag newgroup66 -GroupDelta
.\tools\bench-agent.ps1 @common -Tag newbase66
.\tools\bench-agent.ps1 @common -Tag newbase66b
.\tools\bench-agent.ps1 @common -Tag newgroup66b -GroupDelta
python tools/spec150.py new-group66b @opts --group-delta
python tools/spec150.py new-base66b @opts
```

The `capture` and `export` modes of `tools/session66.py` expect the recorded v66 binary hash, local v65 reference, profiler installation and unique capture paths. Never overwrite a previous run. The sparse experiment uses a separate build. Run one comparison at a time.

```powershell
cmake -S . -B build/heads66 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/heads66 --parallel 2 --target full_heads
foreach ($seed in 66..69) { .\build\heads66\full_heads.exe $seed }
$metrics = python -c "import sys; sys.path.insert(0,'tools'); import shared65; print(','.join(shared65.COUNTS.values()))"
foreach ($arm in 6,10) { ncu.bat --profile-from-start off --launch-count 2 --metrics $metrics .\build\heads66\full_heads.exe 66 256 $arm }
ncu.bat --profile-from-start off --launch-count 2 --metrics $metrics .\build\heads66\full_heads.exe 66 2 10
```

## v65 two-chunk expert groups

See the [end-to-end comparison](../docs/EXPERT_WINDOWS.md), [native code](https://github.com/notmike101/qraft/commit/c629ace5ae841b8609cf50619c33bd38ad7abe07) and [qualification gates](../docs/PERFORMANCE_GOAL.md). These checks use published files and Python with assertions enabled.

```powershell
python tools/trials65.py
python tools/session65.py
python tools/yield65.py
python tools/shared65.py
python tools/delta65.py
python tools/lookup65.py
```

- [Starts](v65-attempts.csv), [requests](v65-trials.csv), [prefill progress](v65-chunks.csv), [follow-up input](v65-waits.csv), [widths](v65-rounds.csv), [yield and cost](v65-yield.csv) and [hardware](v65-hardware.csv) cover independent unprofiled processes.
- [Standalone gate results](v65-gate.csv), [down checks](v65-down.csv) and [hashes](v65-checks.csv) record the two-chunk calculation. A separate Nsight Systems session produced the [sampler audit](v65-audit.csv), [sweep timelines](v65-sweeps.csv), [launch shapes](v65-shapes.csv), [Q8 products](v65-products.csv), [target rounds](v65-targets.csv) and [exclusive time](v65-verification.csv). The native trace includes the prefill route logger.
- The two independent kernel studies have [Q8 timings](v65-shared.csv), [paired summary](v65-shared-summary.csv) and [Compute counters](v65-shared-compute.csv), plus [recurrent timings](v65-delta.csv), [paired summary](v65-delta-summary.csv) and [Compute counters](v65-delta-compute.csv). These studies do not change the verifier.

- The [offline history proposals](v65-lookup.csv) and their [modeled costs](v65-lookup-cost.csv) use the private v65 agent and v62 fixed proposal archives for outcome scoring. `python tools/lookup65.py export` also requires the v65 trial logs and `history65.exe` to tokenize the original four inputs on the CPU. `python tools/lookup65.py capture` recorded the review again with the v65 binary after the old audit failed to reproduce all decisions. Keep this separate from timings. It requires new local paths, an idle GPU and the recorded workload. The replay uses the [v62 CPU proposal scorer](../tests/proposal_replay.cpp). Public validation recomputes the costs alone. No proposal from a recorded future answer is available during inference.

### Timing the requests

For new runs, initialize `$common` and `$opts` using the variable assignments in [v58](#v58-prefill-investigation) and [v64](#v64-paired-expert-routes). Skip the earlier example launches. Replace the earlier executable paths and set `$env:QWEN_EXE` after building here. Keep `HistoryLabel='agent57-cache-packed'` and all other v64 settings, including removal of the old prompt path from `$opts`. The harness needs the original local fixed prompt and frozen agent history, model files, DFlash2 and workstation tools. Use fresh output labels. Check for a single idle GPU with 23,000 MiB free before each start.

```powershell
cmake -S . -B build/window65 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/window65 --parallel 2 --target spec150 route_window window_down verify draw_policy host_workers selector_test
ctest --test-dir build/window65 -R '^(verify|draw_policy|host_workers|selector_test)$' --output-on-failure
$common.Candidate = 'build/window65/spec150.exe'
$common.PairRoutes = $true
$env:QWEN_EXE = (Resolve-Path $common.Candidate).Path
$opts += '--pair-routes'
python tools/spec150.py new-window65 @opts --route-window
python tools/spec150.py new-base65 @opts
.\tools\bench-agent.ps1 @common -Tag newbase65
.\tools\bench-agent.ps1 @common -Tag newwindow65 -RouteWindow
.\tools\bench-agent.ps1 @common -Tag newwindow65b -RouteWindow
.\tools\bench-agent.ps1 @common -Tag newbase65b
python tools/spec150.py new-base65b @opts
python tools/spec150.py new-window65b @opts --route-window
```

### Diagnostics

For the historical v65 diagnostic, `python tools/session65.py capture` requires the recorded binary hash, the v64 trial archives and unused output paths. It launches a fresh agent process under Nsight Systems. `python tools/session65.py export` checks its SQL trace against the original workload and the earlier route and draw logs. `python tools/shared65.py products` uses the v64 and v65 SQLite databases to separate Q8 kernels that share launch dimensions. The `export` modes use local identifiers, file fingerprints and private traces. Choose distinct paths for new data and keep the original measurements intact.

The first two GPU tests below require the local v64 ranked-route trace and the weights. The Q8 test uses real packed weights and generated FP32 input. The recurrence test uses generated input and a nonzero initial state. Run each workload separately in the x64 developer shell with the same idle checks. Save stdout, stderr and executable hashes under new labels.

```powershell
.\build\window65\route_window.exe 64
.\build\window65\window_down.exe
cmake -S . -B build/shared65 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/shared65 --parallel 2 --target shared_input delta_group history65
foreach ($seed in 65..68) { .\build\shared65\shared_input.exe $seed }
foreach ($seed in 65..68) { .\build\shared65\delta_group.exe $seed }
$metrics = python -c "import sys; sys.path.insert(0,'tools'); import shared65; print(','.join(shared65.COUNTS.values()))"
ncu.bat --profile-from-start off --launch-count 5 --metrics $metrics .\build\shared65\shared_input.exe 65 blk.0.attn_qkv_gate.weight 2
ncu.bat --profile-from-start off --launch-count 4 --metrics $metrics .\build\shared65\shared_input.exe 65 blk.0.attn_qkv_gate.weight 7
foreach ($arm in 10,15) { ncu.bat --profile-from-start off --launch-count 2 --metrics $metrics .\build\shared65\delta_group.exe 65 $arm }
```

## v64 paired expert routes

See [results and kernel design](../docs/PAIRED_ROUTES.md), [native source](https://github.com/notmike101/qraft/commit/242e2b5933b9dfd2d90ce8c2fefc14b010bab35f) and [qualification targets](../docs/PERFORMANCE_GOAL.md). Recalculate the public records on a CPU from the repository root with assertions enabled.

```powershell
python tools/route64.py
python tools/pairs64.py
python tools/trials64.py
python tools/session64.py
python tools/window64.py
python tools/incident64.py
python tools/dialect64.py
```

- The [routing counts](v64-routing.csv) summarize one separate fresh 74-file review. The engine wrote its routing choices for offline inspection. No inference program reads the trace.
- The [gate/up samples](v64-pairs.csv), [down samples](v64-down.csv), [paired comparisons](v64-summary.csv), [Nsight Compute counters](v64-compute.csv) and [compiled instruction counts](v64-assembly.csv) describe the isolated CUDA tests.
- For elapsed time, see the [process order](v64-attempts.csv), [requests](v64-trials.csv), [per-width measurements](v64-rounds.csv), [input progress](v64-chunks.csv), [waits](v64-waits.csv) and [hardware samples](v64-hardware.csv).
- Separate Nsight Systems diagnostics cover [sweeps](v64-sweeps.csv), [launch shapes](v64-shapes.csv), [routed products](v64-experts.csv), [individual verification rounds](v64-targets.csv), [exclusive kernel time](v64-verification.csv) and [draw comparisons](v64-audit.csv).

Use the [v58 setup](#v58-prefill-investigation) in a fresh x64 developer shell. Initialize `$common` and `$opts` there, removing the obsolete saved prompt path after `--fresh` as shown. Use the local model and draft files and original frozen review. Run one standalone process at a time with at least 23,000 MiB free before launch. Use fresh labels each time.

```powershell
cmake -S . -B build/routes64 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/routes64 --parallel 2 --target spec150 route_pairs route_down route_window verify draw_policy host_workers selector_test
ctest --test-dir build/routes64 -R '^(verify|draw_policy|host_workers|selector_test)$' --output-on-failure
$common.Candidate = 'build/routes64/spec150.exe'
$common.HistoryLabel = 'agent57-cache-packed'
$common.ProtectedExperts = 0
$common.ShapeQ8 = $true
$common.WideQ4 = $true
$common.DrawWeight = 0.5
$common.ZipQ8 = $true
$common.ZipDown = $true
$common.TailSkip = $true
$common.ResidualQ8 = $true
$common.NarrowQ8 = $true
$env:QWEN_EXE = (Resolve-Path $common.Candidate).Path
$keep = [array]::IndexOf($opts, '--expert-keep') + 1
if ($keep -lt 1 -or $opts[$keep] -ne '96') { throw 'unexpected expert policy' }
$opts[$keep] = '0'
$opts += @('--shape-q8','--wide-q4','--draw-weight','0.5','--zip-q8','--zip-down','--tail-skip','--residual-q8','--narrow-q8')
.\tools\bench-agent.ps1 @common -Tag newpaired64 -PairRoutes
.\tools\bench-agent.ps1 @common -Tag newbase64
python tools/spec150.py newbase64 @opts
python tools/spec150.py newpaired64 @opts --pair-routes
python tools/spec150.py newpaired64b @opts --pair-routes
python tools/spec150.py newbase64b @opts
.\tools\bench-agent.ps1 @common -Tag newbase64b
.\tools\bench-agent.ps1 @common -Tag newpaired64b -PairRoutes
```

For a separate route diagnostic, append `--audit-prefill results/v64-route.bin` to a fresh native command using the original 192,574-token opening. Use a new output path. The raw file is private and contains eight bytes per input token in layer-major order over all 40 layers. The original diagnostic ran the entire four-turn transcript. The offline tests expect this particular length and file path. Use a separate output directory for a new experiment if the file exists already.

```powershell
foreach ($seed in 64..67) {
    .\build\routes64\route_pairs.exe $seed
    .\build\routes64\route_down.exe $seed
}
ncu.bat --profile-from-start off --launch-count 11 .\build\routes64\route_pairs.exe 64 4 17
ncu.bat --profile-from-start off --launch-count 11 .\build\routes64\route_pairs.exe 64 5 26
ncu.bat --profile-from-start off --launch-count 7 .\build\routes64\route_down.exe 64 5 9
ncu.bat --profile-from-start off --launch-count 7 .\build\routes64\route_down.exe 64 6 11
```

For the [512-position samples](v64-window.csv), [summary](v64-window-summary.csv) and [Compute captures](v64-window-compute.csv), use the same local route trace.

```powershell
.\build\routes64\route_window.exe 64
.\build\routes64\route_window.exe 65
ncu.bat --profile-from-start off --launch-count 27 --set detailed --export profiles/new-window4 build/routes64/route_window.exe 64 4
ncu.bat --profile-from-start off --launch-count 28 --set detailed --export profiles/new-window5 build/routes64/route_window.exe 64 5
```

For a new [pytest incident](v64-incident.csv), start from the v64 `$common` above in a clean PowerShell session. Use pytest 9.1.1 and pluggy 1.6.0 in the selected Python installation or an existing frozen opening. The [manifest](v64-incident-files.csv) allows source verification without publishing dependency code. Compare file and prompt fingerprints before comparing user-visible results. The initial count freezes the history. Each measured start tokenizes and evaluates it again. The harness interprets a restricted predicate syntax and never runs a generated patch.

```powershell
$common.Case = 'pytest'
$common.Remove('HistoryLabel')
.\tools\bench-agent.ps1 @common -Count -Tag newcount
$common.HistoryLabel = 'agent63-pytest-newcount'
.\tools\bench-agent.ps1 @common -Tag newcontrol
.\tools\bench-agent.ps1 @common -Tag newcandidate -PairRoutes
.\tools\bench-agent.ps1 @common -Tag newcandidateb -PairRoutes
.\tools\bench-agent.ps1 @common -Tag newcontrolb
```

To compare [device instructions](v64-dialect.csv) without launching a workload, use a new directory. The exporter also needs the recorded v64 native executable.

```powershell
New-Item -Type Directory build/dialect64-new
foreach ($std in 17,20) {
    nvcc --cubin -arch=sm_86 -std=c++$std -lineinfo -DNDEBUG -Xcompiler=/utf-8 tests/dialect64.cu -o build/dialect64-new/std$std.cubin
}
python tools/dialect64.py export build/dialect64-new
```

For a separate test of the activation layout, run the following in the x64 developer shell with an idle RTX 3090, the CUDA 13.3 Windows toolkit and Python assertions enabled. Use fresh output directories. The [layout results](v64-layouts.csv) and [instruction records](v64-layouts-code.csv) are checked with `python tools/layouts64.py`.

```powershell
python tools/nvvm64.py build/ir-new
cl /std:c++17 /O2 /EHsc /I"$env:CUDA_PATH\include" tests/layouts.cpp /Fo:build/ir-new/layouts.obj /Fe:build/ir-new/layouts.exe /link "$env:CUDA_PATH\lib\x64\cuda.lib"
$symbols = cuobjdump --dump-resource-usage build/dialect64-new/std17.cubin
$fn = ($symbols | Select-String 'Function (_Z12zipPositions[^:]+):').Matches.Groups[1].Value
if (!$fn) { throw 'layout kernel not found' }
foreach ($trial in 1..4) {
    .\build\ir-new\layouts.exe build/dialect64-new/std17.cubin build/dialect64-new/std20.cubin build/ir-new/zip4.cubin $fn > "results/newlayout-$trial.csv"
    if ($LASTEXITCODE) { throw 'layout trial failed' }
}
```

The [probe list and assembly checks](../tools/pairs64.py) define the compared arms and use `cuobjdump`. Use the counters from [zip60.py](../tools/zip60.py) with the selected launches. The `export` subcommands read original private measurements, traces and executable archives to regenerate the published tables. `python tools/route64.py capture` and `python tools/session64.py capture` require the original archived binaries, histories, matching fingerprints and unused paths. New runs need their own records. Keep both diagnostics separate from the eight unprofiled trials.

## v63 grouped Q8 projections

[Results and limitations](../docs/Q8_TILES.md) · [Engine source](https://github.com/notmike101/qraft/commit/1e0e3c5edbbfc0e62baa9f827e0d80c05de46d65) · [Frozen performance goals](../docs/PERFORMANCE_GOAL.md)

Recalculate the published measurements on a CPU with Python assertions enabled.

```powershell
python tools/tiles63.py
python tools/trials63.py
python tools/session63.py
```

The [prompt timings](v63-residual.csv) and [one- and two-position timings](v63-input.csv) include every variant. The [paired summary](v63-tiles.csv) groups by seed and launch order. [Nsight Compute](v63-compute.csv) reports individual kernels including layout conversion. See the [process timeline](v63-attempts.csv) and [excluded start](v63-exclusions.csv) for the failed headroom check and its repeat. Use the [unprofiled trials](v63-trials.csv), [verification widths](v63-rounds.csv), [tool waits](v63-waits.csv), [prefill progress](v63-chunks.csv) and [hardware](v63-hardware.csv) for user-facing rates. The [sweeps](v63-sweeps.csv), [launch shapes](v63-shapes.csv), [Q8 products](v63-products.csv), [target rounds](v63-targets.csv), [exclusive time](v63-verification.csv) and [draw checks](v63-audit.csv) come from separate Systems traces.

For a local comparison use an x64 developer shell, the [local model files](#model-files) and the private frozen four-turn history. Initialize only the `$common` and `$opts` variables from [v58](#v58-prefill-investigation) in a new shell. In `$opts`, remove the saved prompt path following `--fresh` as shown there. Use unused labels on each repeat. Run one process at a time on an otherwise idle GPU with at least 23,000 MiB free before launch.

```powershell
cmake -S . -B build/q8tiles63 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/q8tiles63 --parallel 2 --target spec150 residual_q8 input_q8 verify draw_policy host_workers selector_test
ctest --test-dir build/q8tiles63 -R '^(verify|draw_policy|host_workers|selector_test)$' --output-on-failure
$common.Candidate = 'build/q8tiles63/spec150.exe'
$common.HistoryLabel = 'agent57-cache-packed'
$common.ProtectedExperts = 0
$common.ShapeQ8 = $true
$common.WideQ4 = $true
$common.DrawWeight = 0.5
$common.ZipQ8 = $true
$common.ZipDown = $true
$common.TailSkip = $true
$env:QWEN_EXE = (Resolve-Path $common.Candidate).Path
$keep = [array]::IndexOf($opts, '--expert-keep') + 1
if ($keep -lt 1 -or $opts[$keep] -ne '96') { throw 'unexpected expert policy' }
$opts[$keep] = '0'
$opts += @('--shape-q8','--wide-q4','--draw-weight','0.5','--zip-q8','--zip-down','--tail-skip')
.\tools\bench-agent.ps1 @common -Tag newtiles63 -ResidualQ8 -NarrowQ8
.\tools\bench-agent.ps1 @common -Tag newbase63
python tools/spec150.py newbase63 @opts
python tools/spec150.py newtiles63 @opts --residual-q8 --narrow-q8
python tools/spec150.py newtiles63b @opts --residual-q8 --narrow-q8
python tools/spec150.py newbase63b @opts
.\tools\bench-agent.ps1 @common -Tag newbase63b
.\tools\bench-agent.ps1 @common -Tag newtiles63b -ResidualQ8 -NarrowQ8
```

For the isolated CUDA tests, run each executable with each seed from 63 through 66. The optional tensor key or input family and arm select a short GPU profiler range. Use the counters in [zip60.py](../tools/zip60.py) with `--profile-from-start off`. For example, the shared product and single-position attention probes use the following commands.

```powershell
.\build\q8tiles63\residual_q8.exe 63
.\build\q8tiles63\input_q8.exe 63
ncu.bat --profile-from-start off --launch-count 3 .\build\q8tiles63\residual_q8.exe 63 blk.0.ffn_up_shexp.weight 14
ncu.bat --profile-from-start off --launch-count 2 .\build\q8tiles63\input_q8.exe 63 qsa1 17
```

On the original workstation, the `export` subcommands read private trial records or profiler files and regenerate the committed tables. `python tools/session63.py capture` requires the verified original executable, private review and unused capture paths. Its export compares the v62 and v63 diagnostics. To study a new build, record its fingerprint, update the run labels and use fresh paths for both the binaries and the evidence.

## v62 draft coverage and target-only rounds

Read the [draft study](../docs/DRAFT_SKIPS.md) for definitions and paired measurements. Run the public checks from the root with Python assertions enabled. These commands use the committed CSV files only.

```powershell
python tools/replay62.py
python tools/affine62.py
python tools/trials62.py
python tools/session62.py
```

The [coverage](v62-coverage.csv), [proposal schedules](v62-plans.csv), [reuse and skip estimates](v62-tails.csv) and [extended vocabulary replay](v62-extensions.csv) come from post-turn diagnostics. The [CUDA event timings](v62-table.csv), [Nsight Compute counters](v62-compute.csv) and [v61 draft ranges and kernels](v62-draft.csv) help price the work. Only the unprofiled [trial records](v62-trials.csv), [per-width costs](v62-rounds.csv), [tool waits](v62-waits.csv), [prompt progress](v62-chunks.csv) and [hardware samples](v62-hardware.csv) describe end-to-end performance. The separate v62 Systems trace includes [the schedule audit](v62-audit.csv), [individual differences](v62-drift.csv), [draft calls](v62-ranges.csv), [target launches](v62-targets.csv) and [exclusive kernel time](v62-verification.csv).

For a new local comparison use the [v58 prerequisites and variables](#v58-prefill-investigation) and a fresh set of labels. The agent harness requires the frozen private review and tool history. Use an x64 VS developer shell. Verify the GPU is idle with at least 23,000 MiB free, then run each process separately.

```powershell
cmake -S . -B build/tails62 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/tails62 --parallel 2 --target spec150 verify draw_policy host_workers selector_test
ctest --test-dir build/tails62 -R '^(verify|draw_policy|host_workers|selector_test)$' --output-on-failure
$common.Candidate = 'build/tails62/spec150.exe'
$common.HistoryLabel = 'agent57-cache-packed'
$common.ProtectedExperts = 0
$common.ShapeQ8 = $true
$common.WideQ4 = $true
$common.DrawWeight = 0.5
$common.ZipQ8 = $true
$common.ZipDown = $true
.\tools\bench-agent.ps1 @common -Tag newskip62 -TailSkip
.\tools\bench-agent.ps1 @common -Tag newbase62
$env:QWEN_EXE = (Resolve-Path $common.Candidate).Path
$keep = [array]::IndexOf($opts, '--expert-keep') + 1
if ($keep -lt 1 -or $opts[$keep] -ne '96') { throw 'unexpected expert policy' }
$opts[$keep] = '0'
$opts += @('--shape-q8','--wide-q4','--draw-weight','0.5','--zip-q8','--zip-down')
python tools/spec150.py newbase62 @opts
python tools/spec150.py newskip62 @opts --tail-skip
python tools/spec150.py newskip62b @opts --tail-skip
python tools/spec150.py newbase62b @opts
.\tools\bench-agent.ps1 @common -Tag newbase62b
.\tools\bench-agent.ps1 @common -Tag newskip62b -TailSkip
```

For independent diagnostics, build `spec150`, `proposal_replay` and `draft_table` in `build/ranks62`. Run `tools/choices62.py capture agent` and `tools/choices62.py capture fixed` with Python to repeat the original v61 settings and record private post-turn data. These commands and the `export` modes are tied to the original local artifacts, paths and binary fingerprints. To study a different run, use the same two audit arguments with new destinations. Keep token IDs, draft activations, traces, histories and outputs private.

```powershell
$dir = 'results/v62-audit-agent'
.\build\ranks62\draft_table.exe $dir > results/new-table-agent.csv
$metrics = python -c "import sys; sys.path.insert(0,'tools'); import zip60; print(','.join(zip60.COUNTERS.values()))"
foreach ($n in 26624,32768,248320) {
    ncu.bat --profile-from-start off --launch-count 3 --metrics $metrics --export "profiles/new-table-$n" build/ranks62/draft_table.exe $dir $n
}
```

Repeat the table test on the fixed capture. The replay exporter invokes the CPU selector on missing local predictions. `python tools/session62.py capture` uses the verified agent candidate in a separate Nsight Systems process with node tracing and live decision replay. Only the normal benchmark harness contributes rates.

The separate [prefill experiment](../docs/DRAFT_SKIPS.md#prefill-experiment-with-shared-quantization-coefficients) tested Q4_K and Q5_K expert gate and up products. See the [paired summary](v62-affine-summary.csv), [individual timings](v62-affine.csv) and [Nsight Compute counters](v62-affine-compute.csv). The test needs the same local weights and routing frequencies as [v61](#v61-routed-down-projections). Run it twice under different output names. Use the metric list above and capture both long and short lists.

```powershell
cmake -S . -B build/affine62 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/affine62 --parallel 2 --target affine_gate
foreach ($tag in 'a','b') {
    .\build\affine62\affine_gate.exe > "results/new-affine-$tag.log"
    if ($LASTEXITCODE) { throw 'expert projection comparison failed' }
}
foreach ($bits in 4,5) {
    foreach ($arm in 11,13) {
        ncu.bat --profile-from-start off --launch-count 4 --metrics $metrics --export "profiles/new-affine-$bits-$arm" build/affine62/affine_gate.exe $bits $arm
    }
}
```

## v61 routed down projections

See the [results and kernel design](../docs/ROUTED_DOWN.md), [initial timings](v61-down.csv), [revised timings](v61-explicit.csv), [initial](v61-compute.csv) and [revised](v61-explicit-compute.csv) Nsight Compute counters. The [trial table](v61-trials.csv) records visible output fingerprints, startup, fresh prefill, first-token times, visible timings and free memory. See also [per-width costs](v61-rounds.csv), [known input waits](v61-waits.csv), [checkpoints](v61-chunks.csv) and [hardware](v61-hardware.csv).

From the repository root, use Python with assertions enabled for the public checks.

```powershell
python tests/verification_intervals.py
python tools/down61.py
python tools/trials61.py
python tools/session61.py
```

Use the [v58 prerequisites](#v58-prefill-investigation) for local measurements. The projection test reads the original model and the 40 × 256 route counts from the local `results/prefix-150000.bin` fixture. Its inputs are synthetic. The full replays start from empty model state. Keep Python assertions enabled, use new labels and leave at least 23,000 MiB free before each workload. Run one GPU process at a time.

```powershell
cmake -S . -B build/lanes61 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/lanes61 --parallel 2 --target spec150 prompt_down verify draw_policy host_workers selector_test
ctest --test-dir build/lanes61 -R '^(verify|draw_policy|host_workers|selector_test)$' --output-on-failure
foreach ($seed in 61..64) {
    .\build\lanes61\prompt_down.exe $seed > "results/new-down-$seed.csv"
    if ($LASTEXITCODE) { throw 'down projection test failed' }
}
$metrics = python -c "import sys; sys.path.insert(0,'tools'); import zip60; print(','.join(zip60.COUNTERS.values()))"
ncu.bat --profile-from-start off --launch-count 6 --metrics $metrics --export profiles/new-q5 build/lanes61/prompt_down.exe 61 5 5
ncu.bat --profile-from-start off --launch-count 6 --metrics $metrics --export profiles/new-q6 build/lanes61/prompt_down.exe 61 6 6
```

For the first version, build `prompt_down` from commit `5846e5d` in a separate directory. Profile arm 5 for both formats. The second build also profiled arm 5 for Q6_K to investigate the register cost. The `export` modes in the audit scripts require the original local files and hashes.

Prepare `$common` and `$opts` as in [v58](#v58-prefill-investigation). Select the original 74-file history and the same demand-based eviction policy in both variants. The control uses the v60 choices inside the new executable. The only switch that differs in a pair is `--zip-down`. The agent run requires the original private history and tools.

```powershell
$common.Candidate = 'build/lanes61/spec150.exe'
$common.HistoryLabel = 'agent57-cache-packed'
$common.ProtectedExperts = 0
.\tools\bench-agent.ps1 @common -Tag newdown61 -ShapeQ8 -WideQ4 -DrawWeight 0.5 -ZipQ8 -ZipDown
.\tools\bench-agent.ps1 @common -Tag newbase61 -ShapeQ8 -WideQ4 -DrawWeight 0.5 -ZipQ8
$env:QWEN_EXE = (Resolve-Path $common.Candidate).Path
$keep = [array]::IndexOf($opts, '--expert-keep') + 1
if ($keep -lt 1 -or $opts[$keep] -ne '96') { throw 'unexpected expert policy' }
$opts[$keep] = '0'
python tools/spec150.py newbase61 @opts --shape-q8 --wide-q4 --draw-weight 0.5 --zip-q8
python tools/spec150.py newdown61 @opts --shape-q8 --wide-q4 --draw-weight 0.5 --zip-q8 --zip-down
python tools/spec150.py newdown61b @opts --shape-q8 --wide-q4 --draw-weight 0.5 --zip-q8 --zip-down
python tools/spec150.py newbase61b @opts --shape-q8 --wide-q4 --draw-weight 0.5 --zip-q8
```

For a separate Nsight Systems run, `python tools/session61.py capture` uses the validated agent process arguments and an unused capture destination. The local `export` mode uses both v60 and v61 traces. Keep the raw histories, model and profiler exports private. The public tables contain [sweep intervals](v61-sweeps.csv), [kernel sizes](v61-shapes.csv), [expert stages](v61-experts.csv), [verification rounds](v61-targets.csv) and [exclusive kernel time](v61-verification.csv).

## v60 four-position Q8 projections

The [projection study](../docs/FOUR_POSITIONS.md) includes [timing samples](v60-zip.csv), [Compute metrics](v60-compute.csv), [per-turn trials](v60-trials.csv), [width counts](v60-rounds.csv), [telemetry](v60-hardware.csv), [fresh prefill checkpoints](v60-chunks.csv) and [input waits](v60-waits.csv). Use Python with assertions enabled from the repository root to check the public data.

```powershell
python tools/zip60.py
python tools/trials60.py
python tools/session60.py
python tools/bounds60.py
```

For local tests use the [v58 prerequisites](#v58-prefill-investigation) and the same weights and toolchain. The projection test requires the two target shards. Run one workload at a time with at least 23,000 MiB of free VRAM. Choose unused file names and experiment labels.

```powershell
cmake -S . -B build/zip60 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/zip60 --parallel 2 --target spec150 prompt_zip verify draw_policy host_workers selector_test
ctest --test-dir build/zip60 -R '^(verify|draw_policy|host_workers|selector_test)$' --output-on-failure
foreach ($seed in 60..63) {
    .\build\zip60\prompt_zip.exe $seed > "results/new-zip-$seed.csv"
    if ($LASTEXITCODE) { throw 'projection comparison failed' }
}
```

To collect Nsight Compute metrics for the reference product, staging and candidate product in order, run this once per tensor. `tools/zip60.py` lists the exact counters. Arm 6 is the variant in the engine.

```powershell
$metrics = python -c "import sys; sys.path.insert(0,'tools'); import zip60; print(','.join(zip60.COUNTERS.values()))"
foreach ($key in 'blk.0.attn_qkv_gate.weight','blk.3.attn_q.weight','blk.0.ssm_out.weight') {
    ncu.bat --profile-from-start off --launch-count 3 --metrics $metrics --export "profiles/new-$key" build/zip60/prompt_zip.exe 60 $key 6
    if ($LASTEXITCODE) { throw 'counter capture failed' }
}
```

To repeat the end-to-end comparison on the original workstation, initialize the `$common` and `$opts` variables in the v58 instructions without starting their examples. The explicit history label requires the original manifest and inputs. This option fails if the history is missing. The agent harness replays the source history, generates new answers and provides tool feedback on each turn.

```powershell
$common.Candidate = 'build/zip60/spec150.exe'
$common.HistoryLabel = 'agent57-cache-packed'
.\tools\bench-agent.ps1 @common -Tag newzip60 -ShapeQ8 -WideQ4 -DrawWeight 0.5 -ZipQ8
.\tools\bench-agent.ps1 @common -Tag newbase60 -ShapeQ8 -WideQ4 -DrawWeight 0.5
$env:QWEN_EXE = (Resolve-Path $common.Candidate).Path
python tools/spec150.py newbase60 @opts --shape-q8 --wide-q4 --draw-weight 0.5
python tools/spec150.py newzip60 @opts --shape-q8 --wide-q4 --draw-weight 0.5 --zip-q8
# A second pair in the opposite order after the separate diagnostic session.
python tools/spec150.py newzip60b @opts --shape-q8 --wide-q4 --draw-weight 0.5 --zip-q8
python tools/spec150.py newbase60b @opts --shape-q8 --wide-q4 --draw-weight 0.5
# Separate retention test following the projection comparisons.
.\tools\bench-agent.ps1 @common -Tag newheat60 -ProtectedExperts 0 -ShapeQ8 -WideQ4 -DrawWeight 0.5 -ZipQ8
```

The [scheduling estimate](v60-bounds.csv) uses the v59 replay and its per-turn width costs. Only aggregate costs and counts are exported. The original private archives are required for `export` modes. `python tools/session60.py capture` checks the previously measured candidate and starts a separate Nsight Systems run with expert logging. Run it only on the original machine with an unused capture destination. Its SQLite export includes the native output. Keep transcripts and route IDs local. `python tools/session60.py export` requires NumPy and produces aggregated [kernel timings](v60-shapes.csv), [copy overlap](v60-sweeps.csv), [miss counts](v60-misses.csv), [copy and gate times](v60-costs.csv), [known-input reuse](v60-known-work.csv) and [policy comparisons](v60-policies.csv).

## v59 expert and scheduling study

[Results and decision rule](../docs/DRAW_AWARE.md) · [Unprofiled trials](v59-trials.csv) · [Round counts](v59-rounds.csv) · [Hardware](v59-hardware.csv) · [Prefill checkpoints](v59-chunks.csv)

To recalculate the width estimates and end-to-end results from anonymized data, run these commands from the repository root with assertions enabled.

```powershell
python tools/forecast59.py
python tools/trials59.py
```

The [v58 prerequisites](#v58-prefill-investigation) apply. Build with the same MSVC standard library used for sampling. The host test checks that previewed draws match the discrete sampler and that the policy leaves its state untouched.

```powershell
cmake -S . -B build/wide59 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/wide59 --parallel 2 --target spec150 draw_policy verify host_workers selector_test
ctest --test-dir build/wide59 -R '^(draw_policy|verify|host_workers|selector_test)$' --output-on-failure
```

With the local archives in place, reuse the `$common` and `$opts` definitions from the v58 instructions. Preserve the v57 prices, sampling and seeds. Use a fresh label and check for competing GPU jobs and 23,000 MiB free before every run.

```powershell
$common.Candidate = 'build/wide59/spec150.exe'
.\tools\bench-agent.ps1 @common -Tag newplan59 -ShapeQ8 -WideQ4 -DrawWeight 0.5
.\tools\bench-agent.ps1 @common -Tag newbase59 -ShapeQ8
$env:QWEN_EXE = (Resolve-Path $common.Candidate).Path
python tools/spec150.py newbase59 @opts --shape-q8
python tools/spec150.py newplan59 @opts --shape-q8 --wide-q4 --draw-weight 0.5
```

The switch `-DrawTrace` adds a post-turn diagnostic. Use a separate label for that run. It replays the draft at all anchors, so its wall time includes work that is absent from the main trials. The private CSV contains probabilities and hashes and should stay local. `draw_policy.exe path/to/audit.csv` reads probabilities, reconstructs the canonical draws and writes hypothetical widths. The estimator uses the v58 agent replay and a historical fixed draft audit, and checks their output bytes and IDs against v57. The private export commands assume the exact archived labels and file paths.

The [complete session profile](../docs/DRAW_AWARE.md#where-the-four-turns-spend-time) separates [prefill intervals](v59-sweeps.csv) and [kernel shapes](v59-shapes.csv), [tool processing](v59-known.csv), [unprofiled waits](v59-waits.csv), [target graphs](v59-targets.csv) and [draft differences](v59-audit.csv). The offline checks above cover the trial comparisons. The two additional commands below cover the trace and the [narrow Q8 trials](v59-narrow.csv) and [Nsight Compute counters](v59-narrow-compute.csv).

```powershell
python tools/session59.py
python tools/narrow59.py
```

On the original workstation, `python tools/session59.py capture` requires the matched candidate archive and a fresh capture destination. It records CUDA graph nodes and NVTX ranges with Nsight Systems. The `export` mode reads the private SQLite trace and the two draft audits. The script intentionally checks paths, hashes and the complete transcript. It will refuse a different build. Keep the raw reports local because they contain model output.

To repeat the isolated Gated DeltaNet test with the local target weights, build the optional target. Run each command separately on an idle GPU. Choose unused output names.

```powershell
cmake --build build/wide59 --target narrow_input
.\build\wide59\narrow_input.exe > results/new-narrow-a.csv
.\build\wide59\narrow_input.exe > results/new-narrow-b.csv
ncu.bat --profile-from-start off --launch-count 2 --set detailed --export profiles/new-input1 build/wide59/narrow_input.exe 1 7
ncu.bat --profile-from-start off --launch-count 2 --set detailed --export profiles/new-input2 build/wide59/narrow_input.exe 2 5
```

The two arguments select the width and the comparison arm. Profiling starts only after every variant passes the bitwise check. Timing mode runs both widths and alternates the arm order on each pass. The verifier used for the paired trials has the original narrow kernels.

## v58 prefill investigation

Read the [sweep and agent measurements](../docs/PREFILL_SWEEPS.md). From the repository root, check the saved data with Python and assertions enabled.

```powershell
python tools/opening58.py
python tools/projections58.py
python tools/trials58.py
python tools/routed58.py
```

The opening audit checks the archived controls against the historical CSV files, recomputes the per-reply rates, checks the 751 full chunks, and matches the graph node counts to all 851 target rounds. The projection audit checks the two independent CUDA event series and the Nsight Compute counters. The 64-token arm is an exploratory measurement. The trial audit compares both switch settings against the same v57 output fingerprints, per-width counts, transfer volumes and memory checks.

For new local runs, use the [fixed setup](#fixed-150k-experiment) and the same machine and model prerequisites as v57. Build the two targets together. Run only one GPU workload at a time with at least 23,000 MiB free, no other inference or profiler processes, and a unique label for each run.

```powershell
cmake -S . -B build/shape58 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/shape58 --parallel 2 --target spec150 prompt_shapes
.\build\shape58\prompt_shapes.exe > results/tiles-new.csv
```

Use [v57 options](v57-args.json) unchanged for the control. Add `--shape-q8` for the experiment. In the workstation's `tools/spec150.py` harness the prompt is inserted after `--fresh`, so remove the prompt string from the argument array before passing it to Python. The historical verifier and prompt archives are required for this harness.

```powershell
$opts = Get-Content benchmarks/v57-args.json -Raw | ConvertFrom-Json
$i = [array]::IndexOf($opts, '--fresh') + 1
if ($i -lt 1) { throw 'missing fixed prompt' }
$opts = $opts[0..($i-1)] + $opts[($i+1)..($opts.Count-1)]
$env:QWEN_EXE = (Resolve-Path build/shape58/spec150.exe).Path
python tools/spec150.py new-fixed-control @opts
python tools/spec150.py new-fixed-test @opts --shape-q8
```

For the full agent session, keep the original frozen cache history on disk. The replay uses local tool results and generates each answer again. Without the history, a new checkout can inspect the public data or run a new investigation on its own inputs. It cannot reproduce these specific tokens from the published fingerprints.

```powershell
$common = @{
    Case='cache'; Candidate='build/shape58/spec150.exe'; SourceRanks='benchmarks/python314.ids'
    DraftRows=26624; WidthMs='8,9.25,11.25,13,15.5,17.75'; MarginalRate=250
    RotateState=$true; FutureKV=$true; PleRows=$true; MixRows=$true
    QueueReplay=$true; LaneSelector=$true; DirectJournal=$true; PrimeGraphs=$true
    ShortGate=$true; VectorGate=$true; SplitPages=$true; PackMix=$true
    PackOutput=$true; WarpCombine=$true; Frozen=$true
}
.\tools\bench-agent.ps1 @common -Tag newcontrol
.\tools\bench-agent.ps1 @common -Tag newtest -ShapeQ8
```

For diagnostics, pass an existing four-turn cache label to `tools/profile-opening.ps1`. The script validates the executable hash, replays just the first turn and exports an Nsight Systems database. The Nsight Compute probe checks correctness before the profiler range and captures the previous kernel and a selected arm.

```powershell
.\tools\profile-opening.ps1 -Label new-opening -Arm agent57-cache-newcontrol
ncu.bat --profile-from-start off --launch-count 2 --set detailed --export profiles/new-hc build/shape58/prompt_shapes.exe blk.0.hc_attn_down_inject.weight 1
```

The [expert tile experiment](../docs/PREFILL_SWEEPS.md#wider-routed-expert-tiles) requires the local `results/prefix-150000.bin` frequency table. This harness reads only the historical counts and samples fresh routes. Run each process separately. It emits a bitwise check and times the baseline and five alternatives. The two optional numeric arguments choose the quantization and arm for a single Nsight Compute comparison.

```powershell
cmake --build build/shape58 --target routed_tiles prompt_experts --parallel 2
.\build\shape58\routed_tiles.exe > results/routed-new-a.log
.\build\shape58\routed_tiles.exe > results/routed-new-b.log
ncu.bat --profile-from-start off --launch-count 2 --set detailed --export profiles/new-routed4 build/shape58/routed_tiles.exe 4 4
```

The local-only `export` modes expect the original labels, executable hashes, archive paths and profiler reports. They regenerate published CSVs, so leave them out when checking a public checkout. Keep the raw transcripts and Nsight captures private.

## Model files

Follow the [directory layout](../README.md#place-the-weights). The development machine recorded the following files. The speculative loader uses byte offsets from [the tensor manifest](../results/v2-taps/manifest.txt), so a differently serialized draft can be incompatible even when the tensor shapes match.

| File | SHA-256 |
|---|---|
| GGUF shard 1 | `c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8` |
| GGUF shard 2 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| BF16 DFlash2 model.safetensors | `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` |

```powershell
Get-FileHash C:\models\Qwen4-35B-A3B\UD-Q4_K_XL\*.gguf -Algorithm SHA256
Get-FileHash C:\models\Qwen4-35B-A3B\DFlash2\model.safetensors -Algorithm SHA256
```

Two calibration inputs are included where the engine reads them. They initialize cache placement. Neither contains the fixed benchmark’s answers.

- [routing.bin](../results/v4-answers/routing.bin) contains per-layer expert counts from generation on a [different synthetic project](../tools/answerprior150.py). SHA-256 `74a7ec982878223ec8f2cdd3fbde1a9103be0069e651a738390fdadc4aa5cebe`.
- [prior.bin](../results/v4-qprobe/prior.bin) contains sampled indexer queries from the independent calibration project. [The exporter](../tools/probekv150.py) adjusts positions for page placement. SHA-256 `0923779d3dea1ba3dbe88d80b5c6879cdb8e48b121b514977619b556f084d7a4`.

## Fixed 150K experiment

Start in the repository root after [configuring CMake](../README.md#compile). Use an idle GPU. The measurements started with at least 23,000 MiB free. The following commands run inference and take several minutes per process. Use PowerShell 7.4 or newer for byte-preserving native stdout redirection. Choose a fresh output directory for each experiment.

```powershell
cmake --build build --parallel 2 --target qwen spec150
nvidia-smi
$dest = New-Item -ItemType Directory -Path ("results/replay-" + (Get-Date -Format yyyyMMdd-HHmmss))
foreach ($version in 'v4','v57') {
    $binary = if ($version -eq 'v4') { '.\build\qwen.exe' } else { '.\build\spec150.exe' }
    $options = @(Get-Content "benchmarks/$version-args.json" -Raw | ConvertFrom-Json)
    foreach ($start in 'A','B') {
        $out = Join-Path $dest.FullName "$version-$start"
        & $binary @options 1> "$out.txt" 2> "$out.log"
        if ($LASTEXITCODE) { throw "Failed $version $start" }
        Get-FileHash "$out.txt" -Algorithm SHA256
        Select-String -Path "$out.log" -Pattern '^run=','^cached=','^prefill_ms='
    }
}
```

[v4 flags](v4-args.json) select the scalar path. [v30](v30-args.json), [v32](v32-args.json), [v33](v33-args.json), [v37](v37-args.json), [v38](v38-args.json), [v39](v39-args.json), [v40](v40-args.json), [v41](v41-args.json), [v42](v42-args.json), [v43](v43-args.json), [v44](v44-args.json), [v45](v45-args.json), [v46](v46-args.json), [v47](v47-args.json), [v48](v48-args.json), [v49](v49-args.json), [v50](v50-args.json), [v51](v51-args.json), [v52](v52-args.json), [v53](v53-args.json), [v54](v54-args.json), [v55](v55-args.json), [v56](v56-args.json) and [v57](v57-args.json) run on `spec150.exe`. Run v45 through v57 from the repository root so the executable can read [the ID ranking](python314.ids). All twenty-four verifier configurations include `--fresh` and the complete task in one argument. The [fixture generator](../src/benchmark_prompt.h) supplies the Python modules to reach exactly 150,000 tokens. Do not pass the JSON as a single string. These settings can be replayed on a new build, but recompilation does not recreate historical binaries.

Look for one full evaluation and five complete prefix hits per process. The recorded answer lengths were 380, 483, 349, 284, 365 and 270 tokens, each followed by EOS. Recompute rates from first and last visible timestamps. A different stop, output hash, input or sampling configuration changes the comparison.

## New multi-turn investigation

Use the same Release build and run the [agent harness](../tools/agent15.py) from the repository root on Windows. It reads the current source tree, stages a cache review, appends tool feedback, and generates four replies. The supplied v14 text summaries are the tool inputs for this scenario. Pick a new label on every run.

```powershell
$trial = 'cache-' + (Get-Date -Format yyyyMMdd-HHmmss)
python tools/agent15.py cache $trial --candidate build/spec150.exe --group-draft --known-input --window-kv --host-six --split-fill --draft-workspace --byte-gate --joint-panels --static-q8 --single-gate --page-filter --interleave-gate --prompt-experts --multi-row --lane-mixer --bias-gate --draft-tiles --signed-down --signed-head --finish-down --tensor-window --finish-gate --finish-panel --width-ms '9.9,12.0,14.1,15.8,19.8,23.6' --marginal-rate 225
```

To use the v44 configuration, append `--tile-norm --group-three --shift-gate --tile-head --row-q8 --score-panel --route-panel --panel-down --cold-separate` to that v33 command. For v45, also append `--draft-rows 24576 --code-vocab --source-ranks benchmarks/python314.ids`. For v46, keep the v45 options and add `--rotate-state --future-kv`. For v47, also append `--ple-rows`. For the v48 experimental kernel, add `--mix-rows` to those options. For v49, set `--width-ms 8,9.5,11,12.5,15.5,18.5 --marginal-rate 250` in place of the earlier price settings. For v50, keep those prices and append `--queue-replay --lane-selector` on x64. For v51, also append `--direct-journal`. For v52, add `--prime-graphs` to v51. For v53, enable `--short-gate --vector-gate` in addition to v52. For v54 add `--split-pages` to the v53 configuration with the existing KV window. For v55 change `--draft-rows 24576` to `--draft-rows 26624`. For v56 change the price argument to `--width-ms 8,9.25,11.25,13,15.5,17.75`. For v57 append `--pack-mix --pack-output --warp-combine`.

The harness writes `results/<label>/turns.csv` and `agent.json`. Adding `--count` selects the input count path. The source files have evolved since the frozen 192,574-token opening history. A newly assembled conversation will have a different length and may exceed the configured capacity. Use `--history <previous-label>` to reuse a locally prepared opening history with a new label.

The published data omit raw session transcripts, external model files, executable archives and binary profiler captures. Some historical scripts, including the original frozen `workday` and `qualify-spec150.ps1` workflows, expect those local archives. The direct commands above avoid the saved-prefix sidecar and historical control executables.

## v154 ten-chunk integration

[Storage and results](../docs/TEN_CHUNKS.md#v154-integration) · [Paired requests](v154-trials.csv) · [Executable and audit hashes](v154-checks.csv) · [Thermal samples](v154-clocks.csv) · [Window timings](v154-stages.csv)

Check the published data offline with assertions enabled. With no step the launcher only lists the plan.

```powershell
python tools/isa154.py
python tools/sweep154.py
python tools/session154.py
python tools/route154.py
python tools/trials154.py
python tools/request_pairs.py 154
python tools/sweep121.py 154
python tools/variation142.py 154
.\tools\paired99.ps1 -Version 154
```

Use the [v147 procedure](#v147-mixed-expert-windows) with `build/ten154/spec150.exe` and [the v154 order](../tools/trials154.py). Both arms use this executable with the v147 flags. Only the treatment adds `--ten-chunks` after `--eight-chunks`. The binary hash and kernel fingerprints describe this build. Keep new builds and labels separate. Use `python tools/isa154.py export` on the original binary to regenerate its instruction table. The capture requires the original v147 review and local Nsight artifacts. Run `python tools/session154.py capture` on an idle GPU, then `python tools/session154.py export` and `python tools/route154.py export`. Check output, draw and route parity before unprofiled timing.

Run `.\tools\paired99.ps1 -Version 154 -Step N` for each unused step from 1 through 8 in order. Preserve attempts, stop on validation failure and export with `python tools/trials154.py export` only after all eight succeed. Across different sweep boundaries compare elapsed intervals at equal token counts. The [stage audit](../tools/route154.py) reports summed work separately from exclusive routed time.

## v155 through v157 offline experiments

Run `python tools/placement155.py`, `python tools/scales156.py` and `python tools/permutation157.py` for the published counts and estimates. With `export`, placement needs the private v126 route audit and calibration file. The scale tests need all nine hashed v90 binary samples. No server or new prompt run is involved. Keep recorded routes and model weights private.

[Layer placement](../docs/EXPERT_INTERSECTIONS.md#v155-redistributing-expert-slots) · [Q8 scale analysis](../docs/PROJECTION_ISSUE.md#v156-exact-scale-reuse)

## v158 through v161 narrow inputs and sharing

[Real verification inputs and streaming loads](../docs/NARROW_INPUTS.md) · [Shared projection costs](../docs/PROJECTION_ISSUE.md#v159-accounting-for-64-row-reuse) · [Paired launches](v161-trials.csv)

Published checks run offline with assertions enabled. The PowerShell invocation without a step only displays labels.

```powershell
python tools/capture158.py
python tools/probe158.py
python tools/sharing159.py
python tools/stream160.py
python tools/isa161.py
python tools/session161.py
python tools/trials161.py
python tools/verification161.py
python tools/request_pairs.py 161
python tools/sweep121.py 161
.\tools\paired99.ps1 -Version 161
```

The following steps require the private Windows workspace, GGUFs and the original v147 run. Original binary hashes refer to the recorded builds. Keep attempts, tensors and raw profiler files local. Use separate paths and labels for rebuilds. Never write over prior runs.

1. Use the release configuration in [the build guide](../README.md#build-and-run) and the targets `capture_narrow`, `replay_narrow`, `stream_narrow` and `spec150`. The three recorded build folders are `build/narrow158`, `build/stream160b` and `build/stream161`. After timing v160, the three tested templates moved from the replay into the engine's `stream_narrow` namespace. Compare instruction hashes when reproducing.
2. On an idle GPU use `python tools/capture158.py capture` and then `python tools/capture158.py export`. This stores tensors under `results/narrow158b`. The earlier `results/narrow158` attempt failed a layer-index guard. Run `replay_narrow.exe 0` and keep the console output as `profiles/v158-narrow-0.exact`. Record the executable's PowerShell `Get-FileHash` JSON at the same stem with extension `.hash`.
3. For each profile use the PowerShell pattern below. Use arm 0 for v158 and 0 through 3 for v160. Store each v160 hash and profile at `profiles/v160-narrow-ARM`. The profiler API brackets only the 12 selected launches. Use `python tools/probe158.py export` for the first comparison. The independent `python tools/sharing159.py export` needs only the original nine v90 samples.
4. Use `python tools/stream160.py isa` before timing the stream experiment. Run two independent launches of `stream_narrow.exe` with arguments `-1` and `-2` outside the profiler. Store output and executable hash JSON in `results/v160-order1.log`, `results/v160-order1.hash` and corresponding order 2 files. Run `python tools/stream160.py export` and after profiling run `python tools/stream160.py counters`.
5. For v161 run `python tools/isa161.py export`, then `python tools/session161.py capture` and `python tools/session161.py export` on an idle system. Follow [the v147 launch protocol](#v147-mixed-expert-windows) with version 161 and [the specified order](../tools/trials161.py). Both arms use the v161 binary on eight chunks. The treatment adds only `--stream-narrow`. Validate each step from 1 through 8 before proceeding. Use `python tools/trials161.py export` only after all raw starts validate.

```powershell
$fields = python -c "import sys;sys.path.insert(0,'tools');from issue90 import FIELDS;print(','.join(FIELDS.values()))"
$exe = 'build/narrow158/replay_narrow.exe'
$arm = 0
$base = "profiles/v158-narrow-$arm"
ncu --profile-from-start off --clock-control none --metrics $fields --export $base $exe $arm
ncu --import "$base.ncu-rep" --page raw --csv --print-units base > "$base-raw.csv"
```

## v162 ten chunks with streaming verification

[Full comparison](../docs/TEN_CHUNKS.md#v162-matched-requests) · [Checksums](v162-checks.csv) · [Launch order](../tools/trials162.py) · [All replies](v162-trials.csv)

To verify the published tables offline, use Python with assertions enabled. The launcher lists the plan when called without a step.

```powershell
python tools/session162.py
python tools/route162.py
python tools/overlap162.py
python tools/trials162.py
python tools/request_pairs.py 162
python tools/sweep121.py 162
python tools/verification161.py 162
python tools/interaction162.py
.\tools\paired99.ps1 -Version 162
```

For a private reproduction, keep the [v161 executable](#v158-through-v161-narrow-inputs-and-sharing) and its original eight-chunk streaming review. Both v162 arms use that executable and end their common options with `--eight-chunks --stream-narrow`. Only the candidate appends `--ten-chunks`. Use distinct output paths for rebuilds and fresh labels for repeats.

1. On an idle GPU run `python tools/session162.py capture` and then `python tools/session162.py export`. Check the draw, route and binary hashes. Run `python tools/route162.py export` using the v161 and v162 Systems SQLite traces. Compare `python tools/sweep121.py 162 trace` at aligned token boundaries. Run `python tools/overlap162.py export` with the v147, v154, v161 and v162 SQLite files to audit individual transfers. Profiled timings stay separate from the benchmark.
2. Run `.\tools\paired99.ps1 -Version 162 -Step N` for unused steps 1 through 8 in sequence. Stop on failure and keep every attempt. After successful validation run `python tools/trials162.py export`. Use the offline commands above to check both orders, including the individual fixed reply floor. The interaction report compares adjacent starts within each experiment. Its clock sensitivity assumes inverse scaling and never replaces measured times.

## v163 residual mixer placement

[Method and results](../docs/FOLDED_MIXER.md#v163-packing-the-last-four-output-columns) · [Placement tests](../tests/placed_mixer.cu) · [Activation stripes](../tests/stripe_mixer.cu)

Run `python tools/placement163.py` and `python tools/placement163.py 164` with assertions enabled to verify the published data. For a local reproduction use the release build and the original GGUFs. Keep the benchmark machine idle. Use new folders for new binaries and retain their hashes. Both compare the complete mixer with the same v161 kernels. No CLI flag enables the probes.

| Series | Build directory | Target | Seeds | Report argument before mode |
| --- | --- | --- | --- | --- |
| 163 | `build/placed163` | `placed_mixer` | 163–166 | omit |
| 164 | `build/stripe164` | `stripe_mixer` | 164–167 | `164` |

Use `isa` mode to verify the original binaries and SM 86 instructions. For each seed run the executable with that seed as its only argument, saving stdout, stderr and PowerShell `Get-FileHash` JSON under `results/vVERSION-mixer-SEED` with extensions `.csv`, `.err` and `.hash`. Use the first seed and a second argument `profile` in a separate Compute Sanitizer memcheck and Nsight Compute run. The profiler API brackets one 256-position example per arm. Use the command pattern above with metrics from `counters78.METRICS.values()`. Save the report, raw counters, hash JSON and two string arguments as a JSON array under `profiles/vVERSION-mixer` with suffixes `.ncu-rep`, `-raw.csv`, `.hash` and `.args`. Run the appropriate report command with `export` appended after all timings and profiles are complete.

## v165 through v167 wide Q8 replay

[Load policy study](../docs/PROJECTION_ISSUE.md#v165-and-v166-packed-code-loads) · [Unrolling](../docs/SIGNED_PROMPT.md#v167-loop-unrolling) · [Timing and parity harness](../tests/span_q8.cu)

Run `python tools/reuse97.py` and `python tools/cache165.py` for the published checks. The latter reconstructs the expected executed counts from exported opcode tables and compares all 72 v165/v166 launches with Compute. For the estimates use v147 launch counts. The v167 reference is the opt-in signed conversion in the same v147 binary.

| Version | Target | Build path | Tag | Seeds |
| --- | --- | --- | --- | --- |
| 165 | prompt_cache | build/cache165 | cache | 165, 166 |
| 166 | cache_control | build/control166 | cache | 166, 167 |
| 167 | unroll_q8 | build/unroll167 | unroll | 167, 168 |

A new reproduction requires the private v90 samples under `results/q8-samples`. Verify the nine SHA-256 values against [the original capture records](v90-compute.csv). Use the release build targeting SM 86 and a separate directory for new binaries. Preserve each build hash and the original records. On an idle GPU run each indicated seed as the executable's sole argument. Store stdout, stderr and PowerShell `Get-FileHash` JSON as `results/vVERSION-TAG-SEED` with suffixes `.csv`, `.err` and `.hash`. Run `compute-sanitizer --tool memcheck --error-exitcode 7 EXE check` and preserve the combined log as `results/vVERSION-memcheck.log`.

For a separate Nsight Compute pass use the following pattern. Keep the binary hash JSON at the same stem with extension `.hash` and the JSON string `"profile"` in `.args`. The profiler API brackets 36 launches. Use `python tools/reuse97.py export VERSION` on the matching build, then `python tools/cache165.py export` after both load tests. Keep private weights and panels local.

```powershell
$fields = python -c "import sys;sys.path.insert(0,'tools');from order92 import FIELDS;print(','.join(FIELDS.values()))"
$exe = 'build/cache165/prompt_cache.exe'
$base = 'profiles/v165-cache'
ncu --profile-from-start off --clock-control none --metrics $fields --export $base $exe profile
ncu --import "$base.ncu-rep" --page raw --csv --print-units base > "$base-raw.csv"
```

## v168 graph setup overlap

Run `python tools/graphs168.py` for [the published graph audit](../docs/PREFILL_GRAPHS.md#v168-graph-setup-for-remainder-windows). Use `python tools/graphs168.py export` with the original v147, v154, v161 and v162 Systems SQLite files. The export checks every expected launch and checks the kernel, copy and idle totals against the recorded timelines before grouping intervals by graph key, sweep and phase.

## v169 signed prefill with streaming verification

[Comparison](../docs/SIGNED_PROMPT.md#v169-matched-requests) · [Launch order](../tools/trials169.py) · [All 40 replies](v169-trials.csv) · [Measurements by process](v169-attempts.csv)

Use the following offline checks. The launcher without a step prints the plan.

```powershell
python tools/session169.py
python tools/projections149.py
python tools/trials169.py
python tools/request_pairs.py 169
python tools/sweep121.py 169
python tools/verification161.py 169
python tools/interaction162.py 169
.\tools\paired99.ps1 -Version 169
```

Use the [v161 binary and review](#v158-through-v161-narrow-inputs-and-sharing). Both arms use `--eight-chunks --stream-narrow`. The treatment appends `--signed-prompt`. Use separate paths for rebuilds and fresh labels for repeats. On an idle GPU, run `python tools/session169.py capture` and then `python tools/session169.py export` with the private inputs and the original v161 capture. Confirm engine, route and draw fingerprints before timing. Run `.\tools\paired99.ps1 -Version 169 -Step N` for unused steps 1 through 8 in order. Keep all attempts. Run `python tools/trials169.py export` after the eight validated starts. Preserve the elapsed gaps between processes when interpreting warm-up and clock differences.

## v170 expert load policies

[Findings](../docs/NARROW_INPUTS.md#v170-expert-gate-and-up-projections) · [Capture](../tests/gate_sample.cuh) · [Replay](../tests/replay_gate.cu) · [Binary hashes](v170-checks.csv) · [Replay hash](v170-replay.csv)

Run `python tools/capture170.py` and `python tools/gates170.py` to check the published evidence offline. Private reproduction uses the frozen v161 review input, the v161 audit and the v89 rendered reference. The capture includes private model data. Keep it local. Use fresh directories and keep the original records. The export tools pin original binary hashes. Record new hashes separately when rebuilding.

```powershell
cmake -S . -B build/gate170 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/gate170 --parallel 2 --target capture_gate replay_gate
python tools/capture170.py capture
python tools/capture170.py export
python tools/gates170.py verify
$exe = 'build/gate170/replay_gate.exe'
foreach ($mode in 'forward','reverse') {
    $base = "results/v170-$mode"
    Get-FileHash $exe | ConvertTo-Json | Set-Content "$base.hash" -Encoding utf8
    & $exe $mode > "$base.csv" 2> "$base.err"
    if ($LASTEXITCODE) { throw $mode }
}
$base = 'profiles/v170-gate'
Get-FileHash $exe | ConvertTo-Json | Set-Content "$base.hash" -Encoding utf8
ConvertTo-Json -InputObject 'profile' | Set-Content "$base.args" -Encoding utf8
$fields = python -c "import sys;sys.path.insert(0,'tools');from order92 import FIELDS;print(','.join(FIELDS.values()))"
ncu --profile-from-start off --clock-control none --metrics $fields --export $base $exe profile
ncu --import "$base.ncu-rep" --page raw --csv --print-units base > "$base-raw.csv"
compute-sanitizer --tool memcheck --error-exitcode 7 $exe check *> results/v170-memcheck.log
python tools/gates170.py export
```

## v171 four-row packing

[Analysis](../docs/PROJECTION_ISSUE.md#v171-packing-four-output-rows-together) · [Controls](v171-replay-isa.csv) · [Raw events](v171-row.csv) · [Nsight Compute](v171-compute.csv)

Run `python tools/reuse97.py` offline. To reproduce with the nine private v90 inputs, follow the [wide Q8 replay procedure](#v165-through-v167-wide-q8-replay) with version 171, target `row_words`, build path `build/row171`, tag `row` and seeds 171 and 172. The separate profiler pass captures 63 launches including packing. Save `results/v171-memcheck.log` and use `python tools/reuse97.py export 171` with the original artifacts. The setup column includes the empty interval for arm zero. Only candidate packing time enters the cost estimates.

## v172 Q6_K capacity and coverage

[Analysis](../docs/WEIGHT_AND_GRID.md#v172-temporary-q6_k-products) · [Aggregate ranks](v172-ranks.csv)

Run `python tools/six172.py` offline. Export with `python tools/six172.py export` only with the private `profiles/v147-session.bin` route log. Rank columns sum the number of 16-route tiles at each rank across windows in a layer and sweep. They preserve neither expert identities nor the route sequence. This is a storage and coverage calculation. It has no new inference timings.

## v173 and v174 Q6_K products

[Prepared weights](../docs/WEIGHT_AND_GRID.md#v173-prepared-q6_k-products) · [Window cache](../docs/WEIGHT_AND_GRID.md#v174-bounded-q6_k-cache) · [Strip checks](../tools/strip173.py) · [Coverage and sensitivity](../tools/price174.py)

Run these offline from the root with Python assertions enabled.

```powershell
python tools/strip173.py
python tools/strip173.py 174
python tools/price174.py
python tools/breakdown174.py 173
python tools/breakdown174.py 174
python tools/steady174.py
```

The `rows` column in both summary files is the inherited v151 arm ID. The `first` field is −1 for all observations, zero for control first or the arm ID for candidate first. Time changes below zero favor the candidate.

| Version | Target | Arm 0 | Arm 2 | Arm 4 |
| --- | --- | --- | --- | --- |
| 173 | prepared_six | Original v147 | Signed 16-bit products | Offset 16-bit products |
| 174 | hot_six | Original v147 | Four offset planes | Fifteen offset planes |

Private reproduction requires the original model and `results/v64-route.bin`. Keep new builds, logs and measurements separate from the archived files. The audit scripts pin the [v173](v173-replay.csv) and [v174](v174-replay.csv) executable hashes. Record the new binary hashes and recheck the controls when rebuilding. In the original measurements both targets used `build/six173`. Run each version separately in an idle session. Use the same seeds for both versions.

```powershell
cmake -S . -B build/six173 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/six173 --parallel 2 --target prepared_six hot_six
# For v174 change $v to 174 and use hot_six.exe.
$v = 173
$exe = 'build/six173/prepared_six.exe'
$version = @(if ($v -eq 174) { '174' })
python tools/strip173.py @version verify
if ($LASTEXITCODE) { throw 'Check binary, routes and control code' }
foreach ($seed in 173,174) {
    $base = "results/v$v-strip-$seed"
    Get-FileHash $exe | ConvertTo-Json | Set-Content "$base.hash" -Encoding utf8
    & $exe $seed > "$base.csv" 2> "$base.err"
    if ($LASTEXITCODE) { throw $seed }
}
$fields = python -c "import sys;sys.path.insert(0,'tools');from order92 import FIELDS;print(','.join(FIELDS.values()))"
foreach ($bits in 4,5) {
    $base = "profiles/v$v-strip-$bits"
    Get-FileHash $exe | ConvertTo-Json | Set-Content "$base.hash" -Encoding utf8
    ConvertTo-Json -InputObject @('173',"$bits") | Set-Content "$base.args" -Encoding utf8
    ncu --profile-from-start off --clock-control none --metrics $fields --export $base $exe 173 $bits
    ncu --import "$base.ncu-rep" --page raw --csv --print-units base > "$base-raw.csv"
    compute-sanitizer --tool memcheck --error-exitcode 7 $exe 173 $bits *> "results/v$v-memcheck-$bits.log"
    if ($LASTEXITCODE) { throw $bits }
}
python tools/strip173.py @version export
python tools/breakdown174.py $v trace
```

After both exports, `python tools/price174.py export` reconstructs the route counts and `python tools/steady174.py trace` runs the two bounded Systems captures. The profiler ends its own child replay after 40 seconds. Only complete layer 16 cases at the five preselected offsets enter the steady comparison. Timing columns in the steady CSVs are summed GPU nanoseconds across `reps` strips. Step −2 is the correctness pass, −1 is warm-up. The gap column includes non-kernel work such as memory clears. Retain the original traces under `profiles/` locally.

## v175 mixer tile size

[Results](../docs/FOLDED_MIXER.md#v175-doubling-the-mixer-tile) · [Timing harness](../tests/mixer_probe.cuh) · [Kernels](../tests/wide_mixer.cu)

Run `python tools/placement163.py 175` offline. For a separate reproduction use the [v163 mixer procedure](#v163-residual-mixer-placement) with target `wide_mixer`, original build path `build/six173`, version 175, executable `wide_mixer.exe` and seeds 175–178. Before timing run `python tools/placement163.py 175 isa` on the matching build. Use `175 profile` for the separate Nsight Compute and sanitizer runs. Set the sample stem to `v175-mixer` and export with `python tools/placement163.py 175 export`.

## v176 through v178 mixer and Q8 replays

[Residual load schedules](../docs/FOLDED_MIXER.md#v176-loading-residuals-before-the-barrier) · [Signed and folded Q8](../docs/SIGNED_PROMPT.md#v177-and-v178-combining-signed-conversion-with-folding)

Run the offline checks from the repository root with Python assertions enabled.

```powershell
python tools/early176.py
python tools/fold77.py
python tools/reuse97.py
python tools/trace177.py
```

| Version | Target | Seeds | Profile arguments | Raw events | Compute | Systems |
| --- | --- | --- | --- | --- | --- | --- |
| 176 | early_mixer | 176–179 | `176 profile` | [events](v176-mixer.csv) | [counters](v176-compute.csv) | [timeline](v176-systems.csv) |
| 177 | signed_fold | 177–178 | `profile` | [events](v177-fold.csv) | [counters](v177-compute.csv) | [timeline](v177-systems.csv) |
| 178 | parity_fold | 178–179 | `profile` | [events](v178-parity.csv) | [counters](v178-compute.csv) | [timeline](v178-systems.csv) |

The archived executables used the Release build in `build/six173`. Use new paths and new run labels for independent reproductions. The export scripts require the archived hashes. Verify each new build against the original machine code before timing. Keep private weights and samples outside Git.

For v176 use the [v163 mixer procedure](#v163-residual-mixer-placement) with `early_mixer` and the seeds above. Use `python tools/early176.py isa` before timing and `python tools/early176.py export` after memcheck and Compute. The [schedule](v176-schedule.csv) records instruction indices. Read 0 through read 3 are the four scalar branch loads in issue order. Check the [shared kernel fingerprints](v176-instructions.csv).

For v177 and v178 use the [v90 samples](#v90-and-v91-projection-replay-and-shared-gate-inputs). The tests need NVML. Arm 0 always uses v147 and arm 1 uses signed conversion. In v177, arms 2 and 3 combine signed conversion with two or three folded stages respectively. In v178, both fold four stages. Arm 2 keeps ordinary conversion and arm 3 uses signed conversion. The two executables share a harness. The winning kernel moved to [parity_prompt.cuh](../src/parity_prompt.cuh) for integration. Recheck the [v177](v177-replay-isa.csv) and [v178](v178-replay-isa.csv) fingerprints on rebuild.

```powershell
# In the archived workspace, with an idle GPU and the original binaries.
foreach ($v in 177,178) {
    python tools/trace177.py verify $v
    if ($LASTEXITCODE) { throw 'Changed sample or kernel' }
}
```

Run each executable in its own process for each seed. Store events, stderr and the JSON from `Get-FileHash` in `results/vVERSION-TAG-SEED` with suffixes `.csv`, `.err` and `.hash`. Use tags `mixer`, `fold` and `parity`, respectively. Run a separate `compute-sanitizer --tool memcheck --error-exitcode 7` using the v176 profile arguments or `check` for v177 and v178. Save `results/vVERSION-memcheck.log`.

For each version set `$base` to `profiles/vVERSION-TAG` and `$exe` to the executable path. Pass the table’s arguments in `$profileArgs`. Save the same hash JSON and the arguments as JSON under `.hash` and `.args` next to both reports. Use a JSON string for a single argument. Collect these separately from timing.

```powershell
nsys profile --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop -t cuda -o $base $exe @profileArgs
nsys export --type sqlite -o "$base.sqlite" "$base.nsys-rep"
$fields = python -c "import sys;sys.path.insert(0,'tools');from order92 import FIELDS;from counters78 import METRICS;print(','.join((METRICS if $v==176 else FIELDS).values()))"
ncu --profile-from-start off --clock-control none --metrics $fields --export $base $exe @profileArgs
ncu --import "$base.ncu-rep" --page raw --csv --print-units base > "$base-raw.csv"
```

After the private runs, export Q8 samples with `python tools/reuse97.py export 177` and `python tools/reuse97.py export 178`. Use `python tools/trace177.py export` to align all 156 launches by signature, grid and block and to calculate the incremental changes relative to signed conversion.

## v210 idle intervals and v211 shared Q8 decoding

[Results and limitations](../docs/PREFILL_HEAT.md) · [Request analysis](../tools/heat210.py) · [Replay kernel](../tests/team_q8.cuh) · [Conversion accounting](../tools/team211.py)

Validate the public data with assertions enabled.

```powershell
python tools/heat210.py
python tools/team211.py
python tools/carry203.py 211
python tests/heat_team.py
```

The idle study uses the v209 executable with both new options off. Reuse the [v209 independent trial setup](#v209-independent-trials) with a newly hashed `results/v210-files.json` for the v58 files. The first and fourth processes sample GPU state over an extra 90 seconds. The middle processes sample once each. Keep the actual wait logs. Keep the scheduler, driver, hardware settings and preceding GPU workload in the report when comparing runs.

```powershell
.\tools\trials209.ps1 -Cooling
foreach ($step in 1..4) { .\tools\trials209.ps1 -Cooling -Step $step }
python tools/heat210.py export
```

Use the nine frozen [v90 replay panels](#v90-and-v91-projection-replay-and-shared-gate-inputs) for the separate Q8 experiment. Use VS 2022 x64 Developer PowerShell 7.4+, CUDA 13.3 and Nsight Compute 2026.2.1. Build from the repo root with the v209 Release Ninja configuration. Keep private logs and captures outside version control. Use a fresh reproduction directory. Before each GPU launch check for competing work, at least 23,000 MiB free VRAM and at least 16 GiB free RAM. Stop on errors. The tile checks exercise one full CTA per candidate and reduction length. Full memcheck and timing traversals compare every output and the 64-word fence on all nine panels.

```powershell
cmake --build build/paired209 --target team_q8
$env:PYTHONPATH = 'C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.2.1\extras\python;tools'
$exe = 'build\paired209\team_q8.exe'
python -c "from sites202 import verify; from pathlib import Path; verify(Path('$exe'))"
python tools/team211.py price
cmd.exe /d /c "compute-sanitizer --tool memcheck --error-exitcode 71 $exe check > results/v211-check.log 2>&1"
foreach ($check in 'racecheck','synccheck') {
    cmd.exe /d /c "compute-sanitizer --tool $check --error-exitcode 71 $exe tile > results/v211-$check.log 2>&1"
}
foreach ($direction in 'forward','reverse') {
    cmd.exe /d /c "$exe $direction > results/v211-$direction.log 2>&1"
}
$metrics = python -c "from issue90 import FIELDS; print(','.join(FIELDS.values()))"
ncu --profile-from-start off --section SourceCounters --warp-sampling-interval 5 --metrics $metrics -o profiles/v211-carry $exe profile
python tools/carry203.py 211 export
```

### v212 input locality

[Full comparison](../docs/PREFILL_HEAT.md#v212-isolating-block-layout). Run `python tools/carry203.py 212` and `python tools/team211.py 212` offline. For a new measurement, use the same prerequisites, safety checks, panels and CUDA counters as v211. Use the `locality_q8` target, `build\paired209\locality_q8.exe` and the `v212-` prefix for all logs and reports. Keep the full `memcheck`, both directions and the 36-launch Nsight Compute profile. The `tile` command is specific to the shared memory variants of v211. Finish with `python tools/carry203.py 212 export`.

## v209 paired experts in the full engine

Read the [integration report](../docs/PAIRED_STAGE.md#four-turn-review). The checks below need only the public tables and Python with assertions enabled.

```powershell
python tools/isa209.py
python tools/session209.py
python tools/impact209.py
python tools/device208.py review
python tests/paired_review.py
```

For a new capture use an unused label and keep the private v147 review, route and draw references, v57 frozen inputs and the eleven [v58 file digests](v58-artifacts.csv). The capture uses the v147 launch with `--paired-experts both` immediately after `--eight-chunks` plus routing and sampling audits. Build the Release `spec150` target in `build/paired209` using the v147 toolchain. Check the binary against [the saved hash](v209-checks.csv). A rebuild with different bytes needs its own identity and validation. In a fresh reproduction directory run `python tools/isa209.py export` first. Verify the device is idle, at least 23,000 MiB VRAM and 16 GiB RAM are free and all artifact hashes match.

Run `python tools/session209.py capture` once. The runner uses Nsight Systems with CUDA graph nodes, NVTX, CUDA and a 50 ms flush interval. Start `python tools/device208.py monitor` in a second terminal during inference. The saved sample starts about 20 s after process launch. Times are relative to the start of polling. After SQLite export run `python tools/session209.py export` and the offline checks above. The private files under `profiles/v209-session.*` contain model output and routing data. Keep them local. Omit the monitor, audits and profiler from timing trials.

### v209 independent trials

Use the same binary and frozen references for all eight steps. First generate `results/v209-files.json` by hashing the eleven local files in v58 order using `Get-FileHash`, then serializing the array with `ConvertTo-Json`. Keep paths local. Use PowerShell 7 with ThreadJob from the repository root. The zero step prints the predeclared order. The launcher checks the saved diagnostic, engine hash, manifest and available resources. The module observer checks the five loaded libraries. Each step takes a new label, verifies the matching v147 command and output and keeps its files.

```powershell
.\tools\trials209.ps1
foreach ($step in 1..8) { .\tools\trials209.ps1 -Step $step }
python tools/trials209.py export
```

Offline, use `python tools/trials209.py` for the full comparison and `python tools/clock209.py` to check clock sensitivity against unchanged starts. Pass `209` to the existing `request_pairs.py`, `sweep121.py`, `verification161.py` and `variation142.py` tools for paired timing, interval breakdowns, verification and sensitivity to clock differences. The numeric `paired_experts` column encodes 0 for off and 1 for `both`. The private validation checks the exact string and argument position.

## v208 combined routed replay

[Results](../docs/PAIRED_STAGE.md) · [Three-arm comparison](../tools/paired208.py) · [Device monitor](../tools/device208.py)

Run `python tools/paired208.py`, `python tools/device208.py` and `python tests/paired_stage.py` to check the saved measurements offline with assertions enabled. The independent hardware log covers later layers only. The event file records both endpoint clocks for every timing.

To repeat on an idle RTX 3090, use the v207 setup below with NVML available, the same private route bytes and the same model shards. Use fresh output labels. Confirm at least 23,000 MiB free and no GPU workload before each process. No hardware control is required. Run the monitor once in a second terminal during the first sweep, before layer 23, with `python tools/device208.py sample`. It reads the last flushed CSV line and samples until the second sweep ends. Its layer field is approximate.

```powershell
cmake --build build/phase201 --target paired_stage
$exe = 'build/phase201/paired_stage.exe'
python tools/paired208.py verify
foreach ($b in 5,4) {
    $base = "results/v208-memcheck-$b"
    Get-FileHash $exe | ConvertTo-Json | Set-Content "$base.hash" -Encoding utf8
    compute-sanitizer --tool memcheck --error-exitcode 71 $exe 210 $b *> "$base.log"
    if ($LASTEXITCODE) { throw 'memcheck' }
}
foreach ($seed in 210,211) {
    $base = "results/v208-strip-$seed"
    Get-FileHash $exe | ConvertTo-Json | Set-Content "$base.hash" -Encoding utf8
    cmd.exe /d /c "build\phase201\paired_stage.exe $seed > $base.csv 2> $base.err"
    if ($LASTEXITCODE) { throw 'routed replay' }
}
python tools/paired208.py export
python tools/device208.py export
```

The archived executable SHA-256 was `a1e84aa371af64aa35eab61741b2b230d573f27da36f121a14de8b15a58a3de6`. Compare all GPU fingerprints after a rebuild. Each run's recorded local hash must match the actual file. The 176 correctness cases per arm include 96 boundary cases recorded with pass −1.

## v206 and v207 Q6_K paired scales

[Findings](../docs/Q6_PAIRS.md) · [Kernel](../src/six_pair.cuh) · [Source analysis](../tools/six206.py) · [Paired analysis](../tools/six207.py)

Use `python tools/six206.py`, `python tools/six207.py` and `python tests/six_pair.py` on the saved data. Keep assertions enabled. These commands do not require CUDA or private operands.

To repeat the measurements use the [v195 setup](#v194-and-v195-routed-down-addressing), the original v195 control binary, the v147 route fingerprint and the local Qwen4 model. Configure Release Ninja in `build/phase201` with CUDA 13.3, architecture 86. Work in a fresh output directory with the same relative paths and empty output labels. Verify executable hashes before running. The exporters pin the archived binaries. For a new build verify the control instructions before recording the new executable hash separately. Start each program on an idle GPU with at least 23,000 MiB free. Run sequentially from x64 Developer PowerShell, stopping on any error.

```powershell
cmake --build build/phase201 --target six_pair
$env:PYTHONPATH = 'C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.2.1\extras\python;tools'
$metrics = python -c "from issue90 import FIELDS; print(','.join(FIELDS.values()))"
$common = @('--profile-from-start','off','--section','SourceCounters','--warp-sampling-interval','5','--metrics',$metrics,'--kernel-name-base','mangled')
$exe = 'build/phase201/six_pair.exe'
ncu @common --kernel-name 'regex:eight_window7projectILi14ELi4ELi16ELi3' -o profiles/v206-six build/address195/down_address.exe 195 5
python tools/six206.py export
foreach ($b in 5,4) {
    $base = "results/v207-memcheck-$b"
    Get-FileHash $exe | ConvertTo-Json | Set-Content "$base.hash" -Encoding utf8
    compute-sanitizer --tool memcheck --error-exitcode 71 $exe 207 $b *> "$base.log"
    if ($LASTEXITCODE) { throw 'memcheck' }
}
ncu @common --kernel-name 'regex:_ZN.*ILi[12].*EEEvPK11RouteGroupsILi2048EEPKN13fusion_window13PanelScheduleIS2_EEPKhPKfPf' -o profiles/v207-six $exe 207 5
foreach ($seed in 207,208) {
    $base = "results/v207-strip-$seed"
    Get-FileHash $exe | ConvertTo-Json | Set-Content "$base.hash" -Encoding utf8
    cmd.exe /d /c "build\phase201\six_pair.exe $seed > $base.csv 2> $base.err"
    if ($LASTEXITCODE) { throw 'strip replay' }
}
python tools/six207.py export
```

The v206 filter selects three control grids. The v207 filter selects 18 grids. Its exporter checks interleaved eight-route kernel identities and retains only the nine 16-route grids in the comparison. Control and candidate use the same precision, lane mapping, expert assignment and strip scratch allocation. The data files contain measurements and instruction fingerprints only. Keep weight files, raw route IDs and Compute reports local.

## v202 through v205 Q8 loop replay

[Findings and all tables](../docs/Q8_LOOP.md) · [Original panel capture](#v90-and-v91-projection-replay-and-shared-gate-inputs) · [PC samples](../tools/sites202.py) · [Four-arm analysis](../tools/carry203.py) · [Two-arm analysis](../tools/pair205.py)

For offline validation run the following with Python assertions enabled.

```powershell
python tools/sites202.py
python tools/carry203.py 203
python tools/carry203.py 204
python tools/pair205.py
python tests/q8_loop.py
```

For a fresh replay use a separate checkout, VS 2022 x64, CUDA 13.3, Nsight Compute 2026.2.1, NVML and the nine private v90 panels in `results/q8-samples`. Keep the original measurements separate. Configure Release with Ninja in `build/phase201` and build targets `replay_q8 carry_q8 long_loop_q8 loop_pair`. Check for an idle device before each standalone launch, with at least 23,000 MiB free. Create empty results and profiles directories as needed before placing the panels. Example commands use PowerShell 7.4+ for native file redirection. Stop on any error.

```powershell
$env:PYTHONPATH = 'C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.2.1\extras\python;tools'
python -c "from sites202 import verify; verify()"
$common = @('--profile-from-start','off','--section','SourceCounters')
$pc = 'smsp__inst_executed.sum,smsp__issue_active.avg.pct_of_peak_sustained_active,gpu__time_duration.sum,launch__registers_per_thread'
ncu @common --warp-sampling-interval 0 --warp-sampling-max-passes 5 --metrics $pc -o profiles/v202-pc build/phase201/replay_q8.exe
ncu @common --warp-sampling-interval 5 --metrics $pc -o profiles/v202-fixed build/phase201/replay_q8.exe
python tools/sites202.py export
$metrics = python -c "from issue90 import FIELDS; print(','.join(FIELDS.values()))"
# Use 203 with carry_q8, then 204 with long_loop_q8
$v = 203
$exe = 'build/phase201/carry_q8.exe'
python -c "from sites202 import verify; from pathlib import Path; verify(Path('$exe'))"
cmd.exe /d /c "compute-sanitizer --tool memcheck --error-exitcode 71 $exe check > results/v$v-check.log 2>&1"
cmd.exe /d /c "$exe forward > results/v$v-forward.log 2>&1"
cmd.exe /d /c "$exe reverse > results/v$v-reverse.log 2>&1"
ncu @common --warp-sampling-interval 5 --metrics $metrics -o profiles/v$v-carry $exe profile
python tools/carry203.py $v export
# After both versions
python tools/pair205.py verify
compute-sanitizer --tool memcheck --error-exitcode 71 build/phase201/loop_pair.exe check
# Run separately with seed 0, 1, 2 and 3
$seed = 0
build/phase201/loop_pair.exe $seed > results/v205-$seed.log
python tools/pair205.py export
```

Use the offline checks on the committed measurements. Export writes new tables. The archived v202 automatic interval capture dropped 464 bytes, so check the new capture for its own drop count. Keep private operands and profiler reports local. Compare the instruction fingerprints even when executable hashes change after a rebuild.

## v201 live phase aging

[Experiment](../docs/LIVE_PHASE.md) · [All CUDA instructions](v201-instructions.csv) · [Layer checks](v201-layers.csv) · [Route and draw fingerprints](v201-proofs.csv) · [All turns](v201-trials.csv) · [Hardware](v201-hardware.csv) · [Clocks](v201-clocks.csv) · [Clock summaries](v201-clock-summary.csv)

Check the published measurements with `python tools/isa201.py`, `python tools/live201.py` and `python tests/live_phase.py`. The instruction check compares against the v192 dispatch. The performance checks read public tables without model files. The Windows option tests import the native benchmark launcher.

For an independent cache review, use a new label and the [v201 argument list](v201-agent.args) with the documented model, draft, calibration and source tree. This generates a new local history. Its prompt may differ from the archived review. To compare policies, reuse the same initial history and remove only the aging options. The example assumes a PowerShell 7 developer shell, a Release build and an idle GPU.

```powershell
$opts = Get-Content benchmarks/v201-agent.args
python tools/agent15.py cache local-blend --candidate build/phase201/spec150.exe @opts
$control = $opts | Where-Object { $_ -notin '--row-aging','--phase-aging' }
python tools/agent15.py cache local-control --candidate build/phase201/spec150.exe --history local-blend @control
```

To reproduce locally, retain the original private v57 cache history, v4 routing calibration, v126 audit, v192 file manifest and `agent147-cache-keep192` control with its executable. Use the registered model paths, CUDA 13.3 and an idle RTX 3090. From the x64 developer shell:

```powershell
cmake -S . -B build/phase201 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/phase201 --parallel 2 --target spec150
python tools/isa201.py export
.\tools\live201.ps1
```

The last command prints the run order without launching inference. The validator pins the measured executable SHA-256. For an independent build use a separate archive, verify the entire instruction comparison and record the new binary hash separately. Keep existing results and labels intact.

Use `.\tools\live201.ps1 -Step 1` and advance one step at a time after validation. The first three starts run blend, control and row aging with both `--draw-trace` and `--route-trace`. The control uses v147 options. Row aging adds `--row-aging`. Blend adds both `--row-aging` and `--phase-aging`. `python tools/live201.py audits` checks all three raw captures from local storage. It compares byte-exact inputs and outputs to the frozen review. It excludes only elapsed tool timing from the task-check comparison.

Steps 4–6 use control, blend and row aging. Steps 7–9 reverse that order. These six launches omit both audits. The launcher checks the archived diagnostics before each timed start, enables clock logging, validates the loaded modules and checks the new review. Keep all starts, including adverse orders. Exclude the three diagnostic starts from rate comparisons. Recreate the public tables with `python tools/live201.py export` after completing the series.

Use `python tools/report201.py` for clean agent comparisons and `python tools/fixed201.py` for [fixed-path compatibility](v201-fixed.csv). The latter uses two additional standalone starts with neither aging option. Select the same binary in `QWEN_EXE`, set `QRAFT_CLOCK_LOG=1`, then run `python tools/spec150.py` separately with labels `v201-fixed-a` and `v201-fixed-b`. Use [v69-fixed.args](v69-fixed.args) followed by `--four-chunks --fused-panel --retire-prefill --six-chunks --drain-sweep --compact-down --lean-reserve --quad-gate --pack-norm --prompt-taps --fold-mixer --inject-mixer --pair-values --eight-chunks`. Start `tools/modules99.ps1 -Label <label> -Version 201` alongside each process to record loaded modules. Use `python tools/fixed201.py export` only for the local archive.

## v199 and v200 GPU lookup replay

[Results and limitations](../docs/GATE_INPUTS.md#v199-and-v200-gpu-lookup-replay) · [v199 event intervals](v199-lookup.csv) · [v200 event intervals](v200-lookup.csv)

Run `python tools/lookup199.py` to check the saved measurements. For fresh measurements, use the same private v126 audit and calibration as v198. The fixture never belongs in Git. Use the Release developer shell, an idle GPU and fresh output names. Run each process separately. Replace `$build` with the build directory.

```powershell
python tools/lookup199.py fixture
cmake --build $build --target lookup_phase lookup_early
foreach ($v in 199,200) {
    $exe = if ($v -eq 199) { "$build/lookup_phase.exe" } else { "$build/lookup_early.exe" }
    $orders = if ($v -eq 199) { 'forward','reverse' } else { 'reverse','forward' }
    foreach ($order in $orders) {
        & $exe results/lookup199.bin $order | Set-Content -Encoding ascii results/v$v-$order.csv
        if ($LASTEXITCODE) { throw "Replay failed" }
    }
    nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node --export=sqlite --output=results/v$v-lookup $exe results/lookup199.bin profile
    if ($LASTEXITCODE) { throw "Capture failed" }
}
compute-sanitizer --tool memcheck --error-exitcode 71 "$build/lookup_early.exe" results/lookup199.bin profile
if ($LASTEXITCODE) { throw "Memory check failed" }
python tools/lookup199.py export
```

Modes 0, 1 and 2 are control, row aging and blend. The two tested executable SHA-256 values were `60783aa2cb28f6d1afb8fc6718ba0a234bc4f4455969ac959a0854dba6c4ca89` and `bd52cf9ea8a6f32bf6f776d7e34e48a6720c15943a1d1041337bdb43fd4ba6ed`. The reader checks the fixture fingerprint before writing. Do not use synthetic logits for live inference.

## v197 gate input replay and v198 expert retention

[Study](../docs/GATE_INPUTS.md) · [Kernel hashes](v197-instructions.csv) · [Nsight Compute](v197-compute.csv) · [Timings](v197-strip.csv) · [Matched medians](v197-summary.csv) · [Review estimates](v197-price.csv) · [Cache replay](v198-phase.csv) · [Cold calls](v198-branches.csv)

Run the checks without weights or a GPU. The synthetic cache tests use NumPy.

```powershell
python tools/fold_gate197.py
python tools/gate197.py
python tools/phase198.py
python tests/expert_phase.py
```

The separate eight-chunk probe uses the [v195 inputs and setup](#v194-and-v195-routed-down-addressing). Build `folded_gate` and `spec150` in Release mode in `build/gate197`. Keep private data, binaries, stderr, argument arrays, full profiler reports and SHA-256 records outside version control. Reserve new run labels when repeating the tests. On an idle RTX 3090 after confirming at least 23,000 MiB free and 16 GiB available host RAM, run one case at a time.

```powershell
python tools/base197.py build/gate197/spec150.exe
$exe = 'build/gate197/folded_gate.exe'
compute-sanitizer --tool memcheck --error-exitcode 9 $exe 197 4
compute-sanitizer --tool memcheck --error-exitcode 9 $exe 197 5
```

Run those same two cases separately under Nsight Compute with `--profile-from-start off --clock-control none` using the counter list in `tools/order92.py`. Export raw CSV in base units. For unprofiled timings use `& $exe 197`, then `& $exe 198`, with no second argument. Check the first log before launching the second. Save each CSV with its executable hash and stderr. `python tools/gate197.py export` checks the private files and creates the public tables. The second seed, 198, is distinct from the v198 offline experiment.

The cache replay requires the v126 private verification routes, agent manifest, log, NumPy and the original calibration. `python tools/phase198.py export` verifies the input digests and reproduces the control counts. It exports layer and phase totals only. `first8` counts fills during the first eight batches of the indicated phase. `cold` counts layer calls with at least one fill. The input phase includes short remainders. Its scope differs from the [v196 known-input timing](../docs/DOWN_ADDRESS.md#v196-expert-transfer-overlap), which covers only complete eight-row groups.

## v194 and v195 routed down addressing

[Findings](../docs/DOWN_ADDRESS.md) · [Paired Systems windows](v194-down.csv) · [GPU instructions](v195-instructions.csv) · [Nsight Compute](v195-compute.csv) · [Raw strip times](v195-strip.csv) · [Matched comparisons](v195-summary.csv)

The [v197 gate permutation](../docs/DOWN_ADDRESS.md#v197-gate-input-permutation) is a host-side arithmetic check. The [v196 expert branch timing](v196-joins.csv) uses the same two Systems exports and no additional model run. Check the published results without the model or a GPU.

```powershell
python tools/exposure194.py
python tools/address195.py
python tools/joins196.py
python tests/down_timeline.py
python tools/fold_gate197.py
```

To regenerate the Systems tables, use `export` on `exposure194.py` and `joins196.py` with the private v147 and v192 review databases under `profiles/`. Keep the original files. Each v194 row represents one grouped layer window. The v196 table groups multi-position expert work by trace, phase, turn, width and layer. Times in ns are sums. The positive tail is the later branch's completion time minus the earlier completion time. A negative difference contributes to the other branch's tail.

The separate v195 executable needs the original GGUF shards, the route file matching [v147](v147-checks.csv), a VS x64 build environment, CUDA 13.3 and an idle GPU. Use fresh labels for each run. Compare the new binary hash and all 19 reference kernels before timing. Archive every command, executable hash and stderr log. Do not overwrite the archived runs.

```powershell
cmake -S . -B build/address195 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/address195 --target down_address
$exe = 'build/address195/down_address.exe'
Get-FileHash $exe
```

Use `compute-sanitizer --tool memcheck --error-exitcode 9 $exe 195 5` and repeat with the last argument set to 4. Those arguments select layers 25 and 2 at position 130816. Run the same two cases separately under Nsight Compute with `--profile-from-start off --clock-control none` and the metrics from `tools/order92.py`. Export each report as raw CSV in base units. The control projects at index 9. Both alternatives prepare at index 9 and project at index 10. Run `& $exe 195` and `& $exe 196` separately without a profiler, checking the first output before starting the second. Both processes require at least 23,000 MiB of free VRAM before model setup. The private file names, executable fingerprint and export checks are in [address195.py](../tools/address195.py). Use `python tools/address195.py export` only with the corresponding full set of logs.

## v192 combined prefill

[Implementation and decision](../docs/PREFILL_REUSE.md) · [Compiler comparison](v192-compile.csv) · [Instruction fingerprints](v192-instructions.csv) · [Fallback use](v192-fallback.csv) · [Draw audit](v192-audit.csv) · [Checksums](v192-checks.csv) · [Profile turns](v192-profile-turns.csv) · [Dispatch counts](v192-shapes.csv) · [Sweep intervals](v192-sweeps.csv) · [Critical path](v192-timeline.csv) · [Regions](v192-impact.csv) · [Products](v192-products.csv) · [Period samples](v192-periods.csv) · [Rounds](v192-targets.csv) · [Verification](v192-verification.csv)

The candidate adds only `--reuse-prefill` to v147. Both modes use the same `spec150.exe`. The control has no new runtime flags. Run these checks from the repository root with Python assertions enabled. The checks read published data and need no model.

```powershell
python tools/isa192.py
python tools/session192.py
python tools/impact192.py
python tools/sweep121.py 192 trace
```

For a new measurement use fresh artifact names and preserve earlier logs. The following workflow requires the frozen histories, reference executable and manifests, private v147 audit and Systems files, full weights, VS x64 tools, CUDA 13.3 and Nsight Systems. The checked-in hashes identify the original binary. Independently verify a rebuild and pin its measured hash for a new run. The build now separates the eight new kernels from the engine CUDA translation unit. Do not concatenate the two sources.

```powershell
cmake -S . -B build/split192 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/split192 --parallel 2 --target spec150
python tools/isa192.py export
python tools/session192.py capture
python tools/session192.py export
python tools/impact192.py export
.\tools\paired99.ps1 -Version 192
```

The last command lists the eight runs without starting inference. Use `-Step 1` through `-Step 8` in order, checking each result before continuing. A step rejects existing artifacts and verifies preceding steps. Use an idle workstation, normal GPU clock control, at least 23,000 MiB of free VRAM before launch, a 640 MiB device floor and 16 GiB available host RAM. Keep profilers off during paired runs. Treat the product table as logical input and output sizes, including rows restored by scatter.

The eight original launches are complete. Two fixture preflight failures started no inference. Preserve their local logs along with every measured start. Use `python tools/trials192.py export` on a complete private set. Run `python tools/drift193.py export` with the two original Systems databases. The following checks need only the published data.

```powershell
python tools/trials192.py
python tools/request_pairs.py 192
python tools/variation142.py 192
python tools/verification161.py 192
python tools/sweep121.py 192
python tools/drift193.py
```

[Paired decision](../docs/PREFILL_REUSE.md#matched-requests) · [Starts](v192-attempts.csv) · [All replies](v192-trials.csv) · [Settings](v192-settings.csv) · [Rounds](v192-rounds.csv) · [Waits](v192-waits.csv) · [Chunks](v192-chunks.csv) · [Anchors](v192-anchors.csv) · [Resources](v192-hardware.csv) · [Clocks](v192-clocks.csv) · [Summary](v192-clock-summary.csv) · [Power](v192-power.csv) · [Temperature](v192-thermal.csv) · [v193 compiler exposure](v193-exposure.csv)

## v189 through v191 prefill experiments

[Graph replay](../docs/FOLDED_MIXER.md#v189-residual-mixer-graph-replay) · [Shared expert](../docs/SHARED_STRIP.md) · [Layer-zero reuse](../docs/FIRST_ROWS.md)

Build the optional targets in Release mode. Use an idle RTX 3090 and the original GGUF shards. Keep separate process logs, CSV, executable hashes and reports for every run under fresh labels. The export modes check the original private files. The following checks only require the repository and Python with assertions enabled.

```powershell
python tools/graph189.py
python tools/shared190.py
python tools/wall190.py
python tools/rows191.py
python tools/wall191.py
```

| Target | Seeds | Timings | Comparisons | Profiling | Code |
| --- | --- | --- | --- | --- | --- |
| `graph_mixer` | 189–192 | [Replay](v189-mixer.csv) | [Medians](v189-summary.csv) | [Systems](v189-systems.csv) | [Instructions](v189-instructions.csv) |
| `shared_strip` | 190, 191 | [Strips](v190-strip.csv) | [Medians](v190-summary.csv) | [Compute](v190-compute.csv) · [Review](v190-review.csv) | [Instructions](v190-instructions.csv) |
| `first_rows` | 191, 192 | [Chunks](v191-rows.csv) | [Totals](v191-summary.csv) | [Systems](v191-systems.csv) · [Review](v191-review.csv) | [Instructions](v191-instructions.csv) |

Pass the seed as the only argument for timing. In summaries, `candidate_first` is −1 for all trials, 0 for the reference first and 1 for the candidate first. For `graph_mixer` use `189 profile` under Compute Sanitizer and Nsight Systems. Trace CUDA with `--cuda-graph-trace=node --sample=none --cpuctxsw=none`, then export SQLite. The shared strip uses the private v64 route file identified in [v147](v147-checks.csv). Run both `190 4` and `190 5` under Compute Sanitizer and Nsight Compute using the [v184 settings](#v183-through-v186-routed-gate-reuse). Use `--tool memcheck --error-exitcode 9` for each memory check.

The layer-zero probe requires `python tools/rows191.py prepare` on the workstation with the frozen v147 and v179 fixed logs, the agent57 inputs and the CPU `history65` tokenizer. This creates a private input file once. Run `191 profile` for adversarial and selected real chunks under Compute Sanitizer and Nsight Systems with the same node tracing flags as v189. Keep input token IDs and full profiler reports private. The two review audits use the original v147 and v179 Systems traces.

## v187 and v188 residual mixer conversion

[Projection results](../docs/FOLDED_MIXER.md#v187-signed-conversion-in-both-projections) · [Panel layouts](../docs/FOLDED_MIXER.md#v188-four-stage-folding-in-the-up-projection) · [Systems probe](v187-systems.csv) · [Request intervals](v187-review.csv)

| Target | Seeds | Timings | Matched comparisons | GPU code | Nsight Compute |
| --- | --- | --- | --- | --- | --- |
| `byte_mixer` | 187–190 | [Samples](v187-mixer.csv) | [Medians](v187-summary.csv) | [Instructions](v187-instructions.csv) | [Counters](v187-compute.csv) |
| `parity_mixer` | 188–191 | [Samples](v188-mixer.csv) | [Medians](v188-summary.csv) | [Instructions](v188-instructions.csv) | [Counters](v188-compute.csv) |

Run the offline checks with Python assertions enabled.

```powershell
python tools/byte187.py
python tools/byte187.py 188
python tools/wall187.py
```

For a new run, build the targets in Release mode with the repository toolchain. On the idle GPU run each executable once per listed seed as its only argument. The probe requires the local weights, generates its own residuals and runs 256 followed by 240 positions. Keep each CSV and executable hash under a fresh label. The `reverse` column selects descending arm order. Each `change_pct` compares to arm zero. The `increment_pct` column compares with the preceding numbered arm. For v188 compare arms two and three directly to arm one for the added effect of the panel change.

Run Compute Sanitizer with `--tool memcheck --error-exitcode 9` on the first seed of each series. For Nsight Compute append `profile` after that seed and pass `--profile-from-start off --clock-control none` with the metrics from `tools/order92.py`. For Systems use `nsys profile --trace=cuda --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop` with the first binary and `187 profile`. Only the 256-position case is profiled. Do not use profiled times in the paired summary. The `export` modes require original private samples, binaries and profiler files. The request audit reuses the v147 and v179 review captures.

## v183 through v186 routed gate reuse

[Results and decisions](../docs/GATE_REUSE.md) · [Window counts](v183-tiles.csv) · [Static load order](v185-issue.csv)

Run the offline checks with Python assertions enabled.

```powershell
python tools/tiles183.py
python tools/linked184.py
python tools/order184.py
python tools/coverage186.py
python tests/gate_panels.py
```

| Test target | Timings | Matched cells | Nsight Compute | GPU code |
| --- | --- | --- | --- | --- |
| `linked_gate` | [v184 strip](v184-strip.csv) | [summary](v184-summary.csv) | [counters](v184-compute.csv) | [instructions](v184-instructions.csv) |
| `pipe_gate` | [v185 strip](v185-strip.csv) | [summary](v185-summary.csv) | [counters](v185-compute.csv) | [instructions](v185-instructions.csv) |
| `expanded_gate` | [v186 strip](v186-strip.csv) | [summary](v186-summary.csv) | [counters](v186-compute.csv) | [instructions](v186-instructions.csv) |

Build the three optional CMake targets in Release mode. Each requires the original GGUF weights and the local v64 routing file identified in [v147 checks](v147-checks.csv). Run each executable with seed `184` and then `185`, in separate processes on an idle GPU. For Compute Sanitizer and Nsight Compute use `184 4` and `184 5` for the two formats. Use `--tool memcheck --error-exitcode 9` for Sanitizer. Use `--profile-from-start off --clock-control none` and the metrics from `tools/order92.py` for Compute. Compare only the unprofiled event samples for speed. A pass of −1 records a correctness case without timing. In the matched cells, `candidate_first` is −1 for all orders, 0 for control first and 1 for candidate first.

`python tools/linked184.py 184 export` regenerates the archived comparison from the original binary, hashes, process logs and raw Compute exports. Substitute 185 or 186 for the other two builds. `python tools/order184.py export` reads the two joined-panel binaries. `python tools/tiles183.py export` needs the original v143 review capture. Rebuilds and new measurements should use fresh labels. Keep weights, routes and local profiler reports private.

## v180 and v181 verification and gate order

Check the [verification traces and gate comparison](../docs/VERIFICATION_TRACES.md) and [Q8 sharing estimate](../docs/PROJECTION_ISSUE.md#v182-sharing-scales-across-exponents) offline with assertions enabled.

```powershell
python tools/profile180.py
python tools/stripe181.py
python tools/powers182.py
```

The [rounds](v180-rounds.csv) and [kernel times](v180-kernels.csv) cover two fresh fixed traces and the v179 coding review. On the original machine, `python tools/capture180.py capture 0` and then `capture 1` require an idle GPU, the original v179 binary and private matched runs. They refuse existing labels. `python tools/profile180.py export` requires all three local SQLite exports. Keep prompts, model data and trace databases private.

Build `striped_gate` explicitly. Run `striped_gate.exe --expert-panels` twice in separate processes using the block test's private v2 control, v4 priors and saved 150K prefix. The [times](v181-times.csv) are microseconds per layer. Type 12 is Q4_K and 13 is Q5_K. Arms 0–3 visit 128, 4, 16 and 64 blocks per band. Runs 0–1 retain the first diagnostic. Runs 2–3 use the guarded build with [measured headroom](v181-margins.csv). For [Compute](v181-compute.csv), use `--profile-from-start off --clock-control none`, the metrics in `tools/order92.py` and the executable option `--expert-panels-profile`. The profiler range begins after releasing the full model. The archival export checks both original executable hashes, [machine code](v181-instructions.csv), private logs and profiler CSV. Use new labels for fresh tests.

`python tools/powers182.py export` needs the hash-matched v90 projection samples. The [scale counts](v182-significands.csv) and [warp exchanges](v182-sharing.csv) contain aggregate counts only. The estimate uses sole-kernel time and never changes inference.

## v179 four-stage signed Q8 prefill

[Study](../docs/SIGNED_PROMPT.md#v179-integrating-four-folded-stages) · [Compiled kernels](v179-instructions.csv) · [GPU traces](v179-timeline.csv) · [Matched pack timing](v179-packs.csv) · [Turn checks](v179-profile-turns.csv)

The development control is [v147](#v147-mixed-expert-windows). Add only `--parity-prompt` to the verifier or `-ParityPrompt` to the agent launcher. Use the same executable for all unprofiled starts. The new projection is opt-in. Keep the v57 and v4-slim rollback configurations.

```powershell
python tools/isa179.py
python tools/session179.py
python tools/packs179.py
python tools/sweep121.py 179 trace
```

To reproduce privately, build Release `spec150` under `build/parity179` and audit the new executable separately. The original hashes, profiles, run names and sample files are immutable inputs to the published checks. Use fresh labels and paths for a repeat. The following commands describe the original capture and trial sequence.

```powershell
python tools/isa179.py export
python tools/session179.py capture
python tools/session179.py export
python tools/packs179.py export
.\tools\paired99.ps1 -Version 179
```

Review the fingerprints and the unused labels before launching steps individually with `.\tools\paired99.ps1 -Version 179 -Step N` in order from 1 through 8. The launcher validates previous runs, preserves separate processes, records module identity and gathers the ordinary clock and transfer logs. It uses the frozen v57 tool feedback and the v147 expert layout.

All eight launches are complete. Do not reuse them. After a complete independent run, `python tools/trials179.py export` reads the private logs and `python tools/floors179.py export` reconstructs the reply margins. The following checks use only the published tables.

```powershell
python tools/trials179.py
python tools/request_pairs.py 179
python tools/sweep121.py 179
python tools/variation142.py 179
python tools/verification161.py 179
python tools/floors179.py
```

[All replies](v179-trials.csv) · [Hardware samples](v179-hardware.csv) · [Clock log](v179-clocks.csv) · [Clock summary](v179-clock-summary.csv) · [Verification rounds](v179-rounds.csv) · [Fixed margin](v179-floor.csv) · [Paired results](../docs/SIGNED_PROMPT.md#v179-paired-requests)

### v213 input and weight sharing

Run `python tools/budget213.py` to verify [the layout estimates](v213-layouts.csv) against v209 timings, v212 counters and historical controls. Use `python tools/budget213.py export` to regenerate them. See [assumptions and decision](../docs/PREFILL_HEAT.md#v213-pricing-two-dimensional-warp-groups). No model or GPU is needed.

## v214 and v215 verification reads and draft value

[Trace boundaries and decisions](../docs/NARROW_DECISIONS.md). Run `python tools/reads214.py`, `python tools/yield215.py` and `python tests/narrow_decisions.py` offline. Recreate the read study with `python tools/reads214.py export` using the original v147 and v209 session SQLite exports. The counter estimates use the archived v158 panels. Run `python tools/yield215.py export` with the original private v65 agent and v62 fixed proposal replays including their first, pred and reuse tables. An optional argument after export selects the archive's results directory. This comparison uses no GPU. Publish aggregates only.

## v216 and v217 recurrent block size and lane grouping

[Results](../docs/LANE_DELTA.md#v216-recurrent-block-sizes). Reuse the [v104 recurrent step replay](#v104-recurrent-step-replay) with its original three private panels, model and NVML. Use separate unused output paths. The Release executables in this study were built under `build/paired209` with targets `block_delta` and `eight_delta`. First run the executable with `check`, then run that check with `compute-sanitizer --tool memcheck --error-exitcode 61`. Keep combined sanitizer output in `results/v216-memcheck.log` or `results/v217-memcheck.log`. Check GPU availability before each process.

For v216 use seeds 216 and 217. For v217 use 217 and 218. Preserve the v104 file suffixes, hashes and profile argument. For each version collect all 72 Compute launches with `--clock-control none`, the v104 metrics, and the executable's `profile` argument. Keep separate unprofiled timings for both orders. Export the raw table with base units. Use `python tools/block216.py export` and `python tools/eight217.py export` on the captured builds, then `python tools/delta_cost216.py export` for both trace weightings. Omit `export` to verify checked-in measurements. A rebuilt executable must be fingerprinted separately.

## v218 combined recurrent and expert path

[Protocol and decisions](../docs/COMBINED_RECURRENT.md). Use the v147 frozen inputs and exact v209 [independent trial setup](#v209-independent-trials). Build the Release SM86 `spec150` target into `build/combined218`. The archived SHA belongs to this specific build. Keep a distinct manifest and new labels on another build.

1. Run `python tools/isa218.py export` to compare the GPU instructions against v209 and v216. On an idle device run `python tools/session218.py capture` followed by `python tools/session218.py export`. Keep the original v147 session SQLite, log and route and draw audits available. Use `python tools/impact218.py trace` for the sweep comparison.
2. Rehash all eleven v58 artifacts to `results/v218-files.json`. Keep the original five loaded-module paths. Run `.\tools\trials209.ps1 -Combined` to print the order, then add `-Step 1` through `-Step 8` in sequence. Each launch starts a new process and checks the previous flags and outputs. Only the candidate adds `--lane-delta --lane-delta-64 --paired-experts both`. Do not combine with `-Cooling`.
3. After all eight exit, run `python tools/trials218.py export`. For offline verification omit `export` on isa218, session218 and trials218. Run `python tools/impact218.py`, `python tests/combined_prefill.py` and the four v209 reports request_pairs, sweep121, variation142 and verification161 with argument `218`. Keep raw private inputs and generated text outside the repository.

## v219 compact attention and projection reuse

Use the [v218 build and process isolation](#v218-combined-recurrent-and-expert-path). The [configuration](../tools/session219.py) combines `--lane-delta --lane-delta-64 --stream-narrow --reuse-prefill --bounded-values --prompt-filter` with v147. Leave paired experts off. Use [the same historical control](../docs/EIGHT_CHUNKS.md#matched-requests) for both workloads.

1. Verify `python tools/isa218.py`. Capture and export the separate diagnostic with `python tools/session219.py capture` then `python tools/session219.py export`. Check the module and model hashes against the eleven v58 records in a fresh local `results/v219-files.json`.
2. Inspect `.\tools\trials209.ps1 -Mix` and launch steps 1 through 8 individually with `-Mix -Step N`. Each label is single use. Preserve the original logs even if validation stops.
3. Run `python tools/trials219.py export`. Recheck published results without inference using `python tools/session219.py`, `python tools/trials219.py`, `python tools/impact218.py 219`, `python tests/combined_prefill.py` and the four reports listed above with argument `219`.

## v220 staged draft inputs

[Method and evidence](../docs/STAGED_DRAFT.md) · [CUDA test](../tests/draft_stage.cu) · [Trial order](../tools/trials220.py)

Use the [v219 inputs and build protocol](#v219-compact-attention-and-projection-reuse). Keep v147 as the control. Add `--stage-draft` to the v219 candidate. Both arms use the same v220 executable.

1. Configure Release SM86 in `build/staged220` and build `spec150` and `draft_stage`. Run `build/staged220/draft_stage.exe`, then `compute-sanitizer --tool memcheck --error-exitcode 17 build/staged220/draft_stage.exe`. Verify the archived engine with `python tools/isa220.py export`. A different local binary needs its own identity and evidence.
2. Preserve the original v147 and v219 traces. Run `python tools/session220.py capture` and `python tools/session220.py export` for the separate Nsight Systems check. Rehash the eleven v58 artifacts to local `results/v220-files.json`.
3. Inspect `.\tools\trials209.ps1 -Staged`. Run `-Staged -Step N` for N from 1 through 8 in order, with one GPU user. Export with `python tools/trials220.py export`.
4. For CPU-only checks use `python tools/isa220.py`, `python tools/session220.py`, `python tools/trials220.py`, `python tools/impact218.py 220`, `python tools/decode220.py` and `python tests/combined_prefill.py`. Pass `220` to request_pairs, sweep121, variation142 and verification161.
