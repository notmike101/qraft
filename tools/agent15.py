"""Replay a source investigation, then drive live, dependent turns on the native CUDA engine."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sysconfig
import time

import bench

FLAGS = "--vocab 65536 --adaptive --split-attn --vector-head --phase --rank --pad-banks --fuse-hc --overlap-qsa --overlap-replay --graph-commit --prompt-vocab --quad --calibrated --router --route-codes --scalar-fast --panels --fast-attn --hc-vec --host-workers 8 --host-load --host-pack --float-matrices --expert-keep 96 --expert-prefix 0.001 --mask-routes --dual-gate --batch-q8 --graph-list --queue-commit --loan --wide-sweep".split()
EXE = Path("build/agent15/spec150.exe")


def save(path, body):
    path.write_text(body, encoding="utf-8", newline="\n")


def dump(path, obj):
    save(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def engine():
    intro = """I'm trying to figure out why the numbers in our GPU benchmark report don't match
the time it actually takes me to get a reply. Trace the path from loading a prompt to
flushing tokens and reporting throughput. Please keep this a local investigation.
Any Python fix has to work with iterators too. Our CI pipes rows in once and can't rewind them."""
    groups = [
        ("Check the build and the user-facing CLI first.", [Path("CMakeLists.txt"),Path("README.md"),Path("src/main.cu")]),
        ("Trace tokenization, model loading, prompt staging and sampling.",
         [Path("src")/s for s in "tokenizer.h model.h benchmark_prompt.h sampling.h host_pack.h host_workers.h checkpoint.h speculation.h".split()]),
        ("Follow the parts that run during a request, including the device memory planner and attention.",
         [Path("src")/s for s in "engine.cuh qsa.cuh parallel_select.cuh attention_tile.cuh kvfifo.cuh residency.cuh relocate.cuh".split()]),
        ("Inspect how weights are staged and batches are computed.",
         sorted(Path("src").glob("*.cuh"))),
        ("Compare the decode microbenchmarks and speculative harness with the CLI.",
         [Path("tests")/s for s in "fast.cu batches.cu spec150.cu proposal.cu block.cu verify.cpp verify_matrix.cu mixer.cu".split()]),
        ("Check how the actual runs are launched and how the logs and rates are verified.",
         [Path("tools")/s for s in "bench.py host_samples.py host_summary.py compare150.py spec150.py report150.py".split()]
         + sorted(Path("tests").glob("*.py"))),
    ]
    question = """I've narrowed this down. The HTML report sometimes crashes on empty results and the
rate seems wrong after a one-token answer. Can you look at the pooled() helper in
tools/spec_report.py? First get the actual function so we can see what it's doing.
Reply with just a JSON read request like {"tool":"read","path":"tools/example.py","symbol":"foo"}."""
    return intro, groups, question


def service(root):
    lib = Path(sysconfig.get_path("stdlib"))
    def package(folder):
        return sorted((lib/folder).glob("*.py"))
    intro = """We've got a flaky production issue. Our gateway deduplicates in-flight requests.
When a mobile client gives up, a desktop user waiting for the same object sometimes gets
CancelledError. I can't reproduce it with a single client. Help me trace the asyncio path
on Windows and check the way the test runner handles cancellation. No changes to Python itself.
The gateway owner has a separate shutdown path. It needs to be able to cancel the upstream
task even after we fix this. Our incident runbook calls this the drain deadline."""
    groups = [
        ("Trace the task and future state transitions and how timeout scopes work.",
         [lib/"asyncio"/f for f in ("tasks.py","futures.py","timeouts.py","exceptions.py","taskgroups.py","runners.py")]),
        ("Check scheduling and delivery of cancellation through the event loop.",
         [lib/"asyncio"/f for f in ("base_events.py","events.py","locks.py","queues.py","mixins.py","coroutines.py","streams.py")]),
        ("Follow transport closure through the Windows proactor and selector implementations.",
         package("asyncio")),
        ("Check the boundary with the executor and shared work queue.",
         package("concurrent/futures")+[lib/"threading.py",lib/"queue.py",lib/"selectors.py"]),
        ("Inspect async test isolation, mock calls and the test runner's exception reporting.",
         package("unittest")),
    ]
    question = """I reduced the gateway code to this. Both callers pass the SAME already-running Task.

# gateway/requests.py
import asyncio

async def wait_for_reply(shared, timeout):
    return await asyncio.wait_for(shared, timeout)

Can you reproduce it before suggesting a fix? The local test tool takes one JSON object,
{"tool":"test","case":"..."} with cases single_client, two_waiters or clean_shutdown.
Pick the best reproducer. Just send the call for now, the runner will give you the result."""
    return intro,groups,question


def cache_review():
    _,groups,_ = engine()
    intro = """I want to get twice the real output speed out of this 3090. A friend suggested
we only keep the experts we use regularly on the card. Go through our CUDA implementation
and the tests first, including how layers move between prefill and generation.
We call the rollback build v4-slim. Keep it available. No changing the model, sampling,
context or which routes the model actually chooses, even for a rare programming language."""
    groups.append(("Check the eviction, correctness and byte accounting experiments.",
                   [Path("tests")/s for s in ("router.cu","relocate.cu","experts.cu","sweep.cu","kvfifo.cu")]
                   + [Path("tools")/s for s in ("policy150.py","expert13.py","compare_cache13.py","expert_cost14.py","kvtraffic150.py")]))
    question = """What if we only load the experts that are regularly used and unload the ones
that aren't? Obviously keep critical ones in. I'm not sure if we're doing this already.
Can you trace a cache miss from the router through the actual weight load and show me
what we'd have to change? Point me to files and symbols I can check. Don't edit anything yet."""
    return intro,groups,question


def prepare(root, case, smoke):
    if case=="hot":
        from hot_case import prepare as revisit
        return revisit(root,smoke)
    if case in ("rollout","ledger"):
        from tickets30 import prepare as continue_ticket
        return continue_ticket(root,case,smoke)
    if case=="transfers":
        from transfers_case import prepare as catchup
        return catchup(root,smoke)
    if case=="reopen":
        from reopen_case import prepare as resume
        return resume(root,smoke)
    root.mkdir()
    from release_case import scenario
    from import_case import scenario as invoices
    from archive_case import scenario as archive
    from cursor_case import scenario as cursor
    from retry_case import scenario as retry
    from pytest_case import scenario as ci_incident
    from wheels_case import scenario as wheel_incident
    scenarios = {"wheels":lambda:wheel_incident(smoke),"pytest":lambda:ci_incident(smoke),
                 "retry":retry,"cursor":cursor,"archive":archive,"invoices":invoices,
                 "release":scenario,"report":engine,"async":lambda:service(root),"cache":cache_review}
    if case in ("batch","mail"):
        from holdout import scenario as independent
        intro, groups, question = independent(case,smoke)
    else:
        intro, groups, question = scenarios[case]()
    save(root/"turn-0.txt", intro)
    save(root/"case.txt",case)
    entries, seen = [], set()
    if smoke and case=="archive":
        groups=[("Check the glob matcher.",[Path(sysconfig.get_path("stdlib"))/"glob.py"])]
    elif smoke and case=="invoices":
        groups=[("Inspect how CSV fields become dictionaries.",[Path(sysconfig.get_path("stdlib"))/"csv.py"])]
    elif smoke and case not in ("pytest","wheels","batch","mail"):
        groups = [("Inspect the expert cache.",[Path("src/residency.cuh")])] if case=="cache" else [("Inspect the launcher and host instrumentation.", [Path("tools/bench.py"),Path("tools/host_samples.py")])]
    for i, (reason, paths) in enumerate(groups):
        files, names = [], []
        for path in paths:
            data = path.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            if sha in seen:
                continue
            seen.add(sha)
            if case in ("pytest","wheels"):
                packages = ("pip",) if case=="wheels" else ("_pytest","pluggy")
                anchors = [j for j,part in enumerate(path.parts) if part in packages]
                name = Path(*path.parts[anchors[-1]:]).as_posix()
            else:
                name = path.as_posix() if not path.is_absolute() else "Lib/"+path.relative_to(sysconfig.get_path("stdlib")).as_posix()
            names.append(name)
            entries.append(dict(group=i,path=name,sha256=sha,bytes=len(data)))
            files.append(f"--- {name} ---\n{data.decode('utf-8-sig').replace(chr(13), '')}")
        assert names
        save(root/f"action-{i}.txt", reason+"\n"+json.dumps(dict(tool="read_files",paths=names)))
        body = "read_files returned\n"+"\n".join(files)
        if i+1 == len(groups):
            body += "\n\nUser follow-up\n"+question
        save(root/f"result-{i}.txt", body)
    dump(root/"manifest.json",entries)


def reuse(root, source, case):
    """Freeze the investigation, never the generated continuation or tool feedback."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+",source):
        raise ValueError("expected a previous run label")
    original = Path("results")/(source+"-inputs")
    root.mkdir()
    if (original/"case.txt").exists() and (original/"case.txt").read_text()!=case:
        raise ValueError("history case mismatch")
    save(root/"case.txt",case)
    manifest = json.loads((original/"manifest.json").read_text(encoding="utf-8"))
    if (case in ("async","invoices","reopen","archive","cursor","retry","ledger","batch","mail")) != all(e["path"].startswith("Lib/") for e in manifest):
        raise ValueError("choose a source from the same case")
    for filename in ["manifest.json","turn-0.txt"]:
        shutil.copyfile(original/filename,root/filename)
    groups=sorted({int(entry["group"]) for entry in manifest})
    if case=="reopen":
        groups.extend(range(len(groups),len(groups)+4))
    if case in ("transfers","ledger","rollout","hot"):
        groups=range(len(list(original.glob("action-*.txt"))))
    for i in groups:
        for kind in ("action","result"):
            filename = f"{kind}-{i}.txt"
            shutil.copyfile(original/filename,root/filename)


class Session:
    def __init__(self, root, case):
        self.root, self.case = root, case
        self.count = 6 if case in ("cursor","retry","ledger","rollout","wheels") else 4
        self.offset = 0
        self.checks = []

    def answer(self, folder):
        with (folder/"out.txt").open("rb") as f:
            f.seek(self.offset)
            answer = f.read().decode("utf-8",errors="replace").replace("\r\n","\n")
            self.offset = f.tell()
        assert answer.endswith("\n")
        save(folder/f"answer-{len(self.checks)}.txt",answer[:-1])
        return answer[:-1]

    def poll(self, proc, folder):
        i = len(self.checks)
        if i>=self.count-1 or f"agent_done={i} " not in (folder/"log.txt").read_text(errors="replace"):
            return
        begin = time.perf_counter()
        from agent_cases import followup
        answer = self.answer(folder)
        verdict, message = followup(self.case,i,answer,self.root)
        save(self.root/f"turn-{i+1}.txt",message)
        verdict["tool_ms"] = round(1000*(time.perf_counter()-begin),3)
        self.checks.append(verdict)
        dump(folder/"checks.json",self.checks)
        proc.stdin.write(b"next\n")
        proc.stdin.flush()

    def finish(self, folder):
        from agent_cases import followup
        assert len(self.checks)==self.count-1
        verdict, _ = followup(self.case,self.count-1,self.answer(folder),self.root)
        self.checks.append(verdict)
        dump(folder/"checks.json",self.checks)
        print(json.dumps(self.checks))


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    p = argparse.ArgumentParser()
    p.add_argument("case", choices=["report","async","cache","release","invoices","reopen","archive","cursor","retry","transfers","ledger","rollout","hot","pytest","wheels","batch","mail"])
    p.add_argument("name")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--smoke",action="store_true")
    mode.add_argument("--history",help="reuse only the initial source history from a prior run label")
    p.add_argument("--accept-fence",action="store_true",help="accept one Markdown JSON block for retry calls")
    p.add_argument("--count",action="store_true")
    p.add_argument("--protected-experts",type=int,default=96,help="number of hot slots per layer, 0 to 96")
    p.add_argument("--choice-trace",action="store_true",help="post-run proposal frames, requires --draw-trace")
    p.add_argument("--draw-trace",action="store_true",help="post-run proposal diagnostic only")
    p.add_argument("--page-trace",action="store_true",help="record logical attention pages with --route-trace")
    p.add_argument("--route-trace",action="store_true",help="collect expert demand for offline analysis only")
    p.add_argument("--candidate",type=Path,default=EXE,help="path to a compatible custom spec150 build")
    p.add_argument("--skip-uncertain",action="store_true")
    p.add_argument("--group-draft",action="store_true")
    p.add_argument("--host-six",action="store_true")
    p.add_argument("--split-fill",action="store_true")
    p.add_argument("--page-filter",action="store_true")
    p.add_argument("--share-head",action="store_true")
    p.add_argument("--draft-rows",type=int,default=65536)
    p.add_argument("--code-vocab", action="store_true")
    p.add_argument("--source-ranks")
    p.add_argument("--rotate-state", action="store_true")
    p.add_argument("--future-kv", action="store_true")
    p.add_argument("--ple-rows", action="store_true")
    p.add_argument("--mix-rows", action="store_true")
    p.add_argument("--queue-replay", action="store_true")
    p.add_argument("--lane-selector", action="store_true")
    p.add_argument("--direct-journal", action="store_true")
    p.add_argument("--prime-graphs", action="store_true")
    p.add_argument("--short-gate", action="store_true")
    p.add_argument("--vector-gate", action="store_true")
    p.add_argument("--split-pages", action="store_true")
    p.add_argument("--zip-q8", action="store_true")
    p.add_argument("--tail-skip", action="store_true")
    p.add_argument("--residual-q8", action="store_true")
    p.add_argument("--narrow-q8", action="store_true")
    p.add_argument("--pair-routes", action="store_true")
    p.add_argument("--route-window", action="store_true")
    p.add_argument("--four-chunks", action="store_true")
    p.add_argument("--fused-panel", action="store_true")
    p.add_argument("--six-chunks", action="store_true")
    p.add_argument("--drain-sweep", action="store_true")
    p.add_argument("--fold-q8", action="store_true")
    p.add_argument("--compact-down", action="store_true")
    p.add_argument("--lean-reserve", action="store_true")
    p.add_argument("--quad-gate", action="store_true")
    p.add_argument("--q6-blocks", action="store_true")
    p.add_argument("--pack-norm", action="store_true")
    p.add_argument("--quad-index", action="store_true")
    p.add_argument("--prefill-select", action="store_true")
    p.add_argument("--prompt-taps", action="store_true")
    p.add_argument("--lane-delta", action="store_true")
    p.add_argument("--lane-delta-64", action="store_true")
    p.add_argument("--fold-q6", action="store_true")
    p.add_argument("--fold-mixer", action="store_true")
    p.add_argument("--inject-mixer", action="store_true")
    p.add_argument("--triple-gate", action="store_true")
    p.add_argument("--pair-values", action="store_true")
    p.add_argument("--paired-experts",choices=("down","both"))
    p.add_argument("--eight-chunks", action="store_true")
    p.add_argument("--stream-narrow", action="store_true")
    p.add_argument("--ten-chunks", action="store_true")
    p.add_argument("--reuse-prefill", action="store_true")
    p.add_argument("--parity-prompt", action="store_true")
    p.add_argument("--signed-prompt", action="store_true")
    p.add_argument("--bounded-values", action="store_true")
    p.add_argument("--prompt-filter", action="store_true")
    p.add_argument("--sweep-tail", action="store_true")
    p.add_argument("--join-draft", action="store_true")
    p.add_argument("--stage-draft", action="store_true")
    p.add_argument("--quad-values", action="store_true")
    p.add_argument("--retire-prefill", action="store_true")
    p.add_argument("--q8-pairs", action="store_true")
    p.add_argument("--group-delta", action="store_true")
    p.add_argument("--eight-heads", action="store_true")
    p.add_argument("--host-overlap", action="store_true")
    p.add_argument("--host-workers", type=int, default=8)
    p.add_argument("--min-free-vram-mib", type=int)
    p.add_argument("--min-free-ram-mib", type=int)
    p.add_argument("--zip-down", action="store_true")
    p.add_argument("--wide-q4", action="store_true")
    p.add_argument("--draw-weight", type=float)
    p.add_argument("--shape-q8", action="store_true")
    p.add_argument("--pack-mix", action="store_true")
    p.add_argument("--pack-output", action="store_true")
    p.add_argument("--warp-combine", action="store_true")
    p.add_argument("--signed-down",action="store_true")
    p.add_argument("--finish-down",action="store_true")
    p.add_argument("--finish-gate",action="store_true")
    p.add_argument("--finish-panel",action="store_true")
    p.add_argument("--tile-norm",action="store_true")
    p.add_argument("--group-three",action="store_true")
    p.add_argument("--shift-gate",action="store_true")
    p.add_argument("--tile-head",action="store_true")
    p.add_argument("--row-q8",action="store_true")
    p.add_argument("--score-panel",action="store_true")
    p.add_argument("--route-panel",action="store_true")
    p.add_argument("--panel-down",action="store_true")
    schedules = p.add_mutually_exclusive_group()
    schedules.add_argument("--cold-gate", action="store_true")
    schedules.add_argument("--cold-separate", action="store_true")
    p.add_argument("--phase-aging",action="store_true")
    p.add_argument("--row-aging",action="store_true")
    p.add_argument("--tensor-window",action="store_true")
    p.add_argument("--signed-head",action="store_true")
    p.add_argument("--draft-tiles",action="store_true")
    p.add_argument("--bias-gate",action="store_true")
    p.add_argument("--lane-mixer",action="store_true")
    p.add_argument("--multi-row",action="store_true")
    p.add_argument("--interleave-gate",action="store_true")
    p.add_argument("--prompt-experts",action="store_true")
    p.add_argument("--single-gate",action="store_true")
    p.add_argument("--single-overlap",action="store_true")
    p.add_argument("--static-q8",action="store_true")
    p.add_argument("--joint-panels",action="store_true")
    p.add_argument("--byte-gate",action="store_true")
    p.add_argument("--draft-workspace",action="store_true")
    p.add_argument("--width-ms")
    p.add_argument("--marginal-rate",type=int)
    p.add_argument("--known-input",action="store_true")
    p.add_argument("--warp-scales",action="store_true")
    p.add_argument("--window-kv",action="store_true")
    a = p.parse_args()
    if a.accept_fence and a.case!="retry":
        p.error("--accept-fence is specific to retry")
    if not 0<=a.protected_experts<=96:
        p.error("long session protection requires at least 64 replaceable slots")
    if not 1 <= a.host_workers <= 20:
        p.error("--host-workers must be in [1,20]")
    for label, value, minimum in (("vram", a.min_free_vram_mib, 640), ("ram", a.min_free_ram_mib, 16384)):
        if value is not None and not minimum <= value <= 1048576:
            p.error(f"--min-free-{label}-mib must be in [{minimum},1048576]")
    if a.phase_aging and not (a.row_aging and a.known_input and (a.cold_gate or a.cold_separate)
                              and a.protected_experts==0):
        p.error("--phase-aging needs --row-aging --known-input, cold gates and --protected-experts 0")
    if a.quad_index and not a.score_panel:
        p.error("--quad-index needs --score-panel")
    if a.prefill_select and not a.score_panel:
        p.error("--prefill-select needs --score-panel")
    if a.prompt_taps and not a.group_delta:
        p.error("--prompt-taps needs --group-delta")
    if a.lane_delta_64 and not a.lane_delta:
        p.error("--lane-delta-64 needs --lane-delta")
    if a.lane_delta and not a.prompt_taps:
        p.error("--lane-delta needs --prompt-taps")
    if a.eight_chunks and (not a.drain_sweep or not a.quad_gate or a.triple_gate or a.q6_blocks or a.fold_q6):
        p.error("--eight-chunks requires --drain-sweep and the ordinary --quad-gate")
    if a.stream_narrow and not (a.narrow_q8 and a.finish_panel and a.pack_mix):
        p.error("--stream-narrow requires --narrow-q8 --finish-panel --pack-mix")
    if a.paired_experts and (not a.eight_chunks or a.ten_chunks or a.reuse_prefill):
        p.error("--paired-experts requires ordinary eight-chunk prefill")
    if a.ten_chunks and not a.eight_chunks:
        p.error("--ten-chunks requires --eight-chunks")
    if a.reuse_prefill and (not a.eight_chunks or a.ten_chunks or not a.inject_mixer or
                            not a.zip_q8 or a.q8_pairs or a.signed_prompt or a.parity_prompt):
        p.error("--reuse-prefill needs eight chunks, injected mixer and ordinary zipped Q8")
    if a.parity_prompt and (not a.zip_q8 or a.q8_pairs or a.signed_prompt):
        p.error("--parity-prompt requires --zip-q8 without --q8-pairs or --signed-prompt")
    if a.signed_prompt and (not a.zip_q8 or a.q8_pairs):
        p.error("--signed-prompt requires --zip-q8 without --q8-pairs")
    if a.bounded_values and (not a.pair_values or a.quad_values):
        p.error("--bounded-values requires --pair-values without --quad-values")
    if a.prompt_filter and (not a.score_panel or a.prefill_select):
        p.error("--prompt-filter requires --score-panel without --prefill-select")
    if a.quad_values and not a.pair_values:
        p.error("--quad-values requires --pair-values")
    if a.triple_gate and (not a.quad_gate or a.fold_q6):
        p.error("--triple-gate requires --quad-gate without --fold-q6")
    if a.inject_mixer and not a.fold_mixer:
        p.error("--inject-mixer requires --fold-mixer")
    if a.fold_mixer and not a.pack_norm:
        p.error("--fold-mixer requires --pack-norm")
    if a.fold_q6 and (not a.quad_gate or a.q6_blocks):
        p.error("--fold-q6 requires --quad-gate without --q6-blocks")
    if a.pack_norm and (not a.residual_q8 or a.fold_q8):
        p.error("--pack-norm needs --residual-q8 without --fold-q8")
    if a.q6_blocks and not a.quad_gate:
        p.error("--q6-blocks needs --quad-gate")
    if a.quad_gate and not a.compact_down:
        p.error("--quad-gate needs --compact-down")
    if a.compact_down and not a.six_chunks:
        p.error("--compact-down needs --six-chunks")
    if a.fold_q8 and not a.residual_q8:
        p.error("--fold-q8 needs --residual-q8")
    if a.drain_sweep and not a.six_chunks:
        p.error("--drain-sweep needs --six-chunks")
    if a.six_chunks and not a.fused_panel:
        p.error("--six-chunks needs --fused-panel")
    if a.fused_panel and not a.four_chunks:
        p.error("--fused-panel needs --four-chunks")
    if a.q8_pairs and not a.zip_q8:
        p.error("--q8-pairs needs --zip-q8")
    if a.host_overlap and not a.future_kv:
        p.error("--host-overlap needs --future-kv")
    flags=FLAGS.copy()
    flags[flags.index("--host-workers")+1] = str(a.host_workers)
    if a.draft_rows%256 or not 256<=a.draft_rows<=248320:
        p.error("draft rows must be a multiple of 256 in [256,248320]")
    flags[flags.index("--vocab")+1]=str(a.draft_rows)
    if a.code_vocab or a.source_ranks:
        flags.append("--code-vocab")
    if a.source_ranks:
        if not Path(a.source_ranks).is_file():
            p.error("missing source ranking")
        flags.extend(["--source-ranks", a.source_ranks])
    flags[flags.index("--expert-keep")+1]=str(a.protected_experts)
    if a.split_fill and not a.host_six:
        p.error("--split-fill needs --host-six")
    if not re.fullmatch(r"[A-Za-z0-9_-]+",a.name):
        p.error("use a new run label")
    root = Path("results")/(a.name+"-inputs")
    if a.history:
        reuse(root,a.history,a.case)
    else:
        prepare(root,a.case,a.smoke)
    if a.accept_fence:
        save(root/"accept-fence.txt","Accept a single fenced JSON object in the tool adapter.")
    if a.case=="archive":
        # Stored separately from the prompt so older runs can still be audited.
        save(root/"preview-v2.txt","Show schema errors and the in-memory file preview.")
    interactive = a.case in ("cursor","retry","ledger","rollout","wheels")
    opts = ["--agent-session",str(root),"--runs", "6" if interactive else "4",
            "--max-new", "768" if interactive else "1536"]
    for flag in ("group_draft","known_input","warp_scales","window_kv","host_six","split_fill","draft_workspace","byte_gate","joint_panels","static_q8","single_gate","single_overlap","page_filter","interleave_gate","prompt_experts","multi_row","lane_mixer","bias_gate","draft_tiles","signed_down","signed_head","finish_down","tensor_window","finish_gate","finish_panel","tile_norm","group_three","shift_gate","tile_head","row_q8","score_panel","route_panel","panel_down","cold_gate","cold_separate","rotate_state","future_kv","ple_rows","mix_rows","queue_replay","lane_selector","direct_journal","prime_graphs","short_gate","vector_gate","split_pages","shape_q8","pack_mix","pack_output","warp_combine","row_aging","phase_aging","share_head","skip_uncertain"):
        if getattr(a,flag):
            opts.append("--"+flag.replace("_","-"))
    if a.wide_q4:
        opts.append("--wide-q4")
    if a.draw_weight is not None:
        if not 0 < a.draw_weight <= 1:
            p.error("draw weight must be in (0,1]")
        opts.extend(["--draw-weight",str(a.draw_weight)])
    if a.zip_q8:
        opts.append("--zip-q8")
    if a.zip_down:
        opts.append("--zip-down")
    if a.tail_skip:
        opts.append("--tail-skip")
    if a.residual_q8:
        opts.append("--residual-q8")
    if a.narrow_q8:
        opts.append("--narrow-q8")
    if a.pair_routes:
        opts.append("--pair-routes")
    if a.route_window:
        opts.append("--route-window")
    if a.group_delta:
        opts.append("--group-delta")
    if a.eight_heads:
        opts.append("--eight-heads")
    if a.host_overlap:
        opts.append("--host-overlap")
    if a.four_chunks:
        opts.append("--four-chunks")
    if a.fused_panel:
        opts.append("--fused-panel")
    if a.retire_prefill:
        opts.append("--retire-prefill")
    if a.six_chunks:
        opts.append("--six-chunks")
    if a.drain_sweep:
        opts.append("--drain-sweep")
    if a.fold_q8:
        opts.append("--fold-q8")
    if a.compact_down:
        opts.append("--compact-down")
    if a.lean_reserve:
        opts.append("--lean-reserve")
    if a.quad_gate:
        opts.append("--quad-gate")
    if a.q6_blocks:
        opts.append("--q6-blocks")
    if a.pack_norm:
        opts.append("--pack-norm")
    if a.quad_index:
        opts.append("--quad-index")
    if a.prefill_select:
        opts.append("--prefill-select")
    if a.prompt_taps:
        opts.append("--prompt-taps")
    if a.lane_delta and not a.lane_delta_64:
        opts.append("--lane-delta")
    if a.fold_q6:
        opts.append("--fold-q6")
    if a.fold_mixer:
        opts.append("--fold-mixer")
    if a.inject_mixer:
        opts.append("--inject-mixer")
    if a.pair_values:
        opts.append("--pair-values")
    if a.eight_chunks:
        opts.append("--eight-chunks")
    if a.lane_delta_64:
        opts.extend(["--lane-delta","--lane-delta-64"])
    if a.paired_experts:
        opts.extend(["--paired-experts",a.paired_experts])
    if a.stream_narrow:
        opts.append("--stream-narrow")
    if a.ten_chunks:
        opts.append("--ten-chunks")
    if a.reuse_prefill:
        opts.append("--reuse-prefill")
    if a.parity_prompt:
        opts.append("--parity-prompt")
    if a.signed_prompt:
        opts.append("--signed-prompt")
    if a.bounded_values:
        opts.append("--bounded-values")
    if a.prompt_filter:
        opts.append("--prompt-filter")
    if a.stage_draft:
        opts.append("--stage-draft")
    if a.sweep_tail:
        opts.append("--sweep-tail")
    if a.join_draft:
        opts.append("--join-draft")
    if a.quad_values:
        opts.append("--quad-values")
    if a.triple_gate:
        opts.append("--triple-gate")
    if a.q8_pairs:
        opts.append("--q8-pairs")
    if a.min_free_vram_mib is not None:
        opts.extend(["--min-free-vram-mib", str(a.min_free_vram_mib)])
    if a.min_free_ram_mib is not None:
        opts.extend(["--min-free-ram-mib", str(a.min_free_ram_mib)])
    if a.draw_trace:
        opts.extend(["--audit-draws",str(Path("results")/(a.name+"-draws.csv"))])
    if a.choice_trace:
        if not a.draw_trace:
            p.error("--choice-trace requires --draw-trace")
        opts.extend(["--audit-choices",str(Path("results")/(a.name+"-choices.bin"))])
    if a.route_trace:
        opts.extend(["--audit-experts",str(Path("results")/(a.name+"-routes.bin"))])
    if a.page_trace:
        if not a.route_trace:
            p.error("--page-trace requires --route-trace")
        opts.extend(["--audit-pages",str(Path("results")/(a.name+"-pages.bin"))])
    if a.width_ms:
        opts.extend(["--width-ms",a.width_ms])
    if a.marginal_rate:
        opts.extend(["--marginal-rate",str(a.marginal_rate)])
    if a.count:
        subprocess.run([a.candidate,*flags,*opts,"--count-session"],check=True)
        return
    exe = Path("build")/f"v4-{a.name}.exe"
    if exe.exists() or (Path("results")/a.name).exists():
        raise FileExistsError(a.name)
    shutil.copy2(a.candidate,exe)
    os.environ["QWEN_EXE"] = str(exe)
    session = Session(root,a.case)
    bench.run(a.name,flags+opts,on_poll=session.poll)
    session.finish(Path("results")/a.name)
    from agent_report import summary
    summary(a.name)


if __name__=="__main__":
    main()
