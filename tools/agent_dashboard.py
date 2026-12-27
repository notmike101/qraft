"""Self-contained results viewer. The source and raw answers remain on this workstation."""
from html import escape
from pathlib import Path
import json
import argparse
from statistics import median
import re

from agent_report import summary


def waits(turns):
    """Group by actual user waits. Keep short function calls separate from prose."""
    rows=[]
    for label,group in (
            ("Opening request",[t for t in turns if not t["turn"]]),
            ("All follow-ups",[t for t in turns if t["turn"]]),
            ("Follow-ups under 64 tokens",[t for t in turns if t["turn"] and t["visible"]<64]),
            ("Follow-ups of 64–255 tokens",[t for t in turns if t["turn"] and 64<=t["visible"]<256]),
            ("Follow-ups of 256+ tokens",[t for t in turns if t["turn"] and t["visible"]>=256])):
        if not group:
            continue
        def seconds(field):
            return median(t[field] for t in group)/1000
        slow=max(t["last_ms"] for t in group)/1000
        rows.append(f"<tr><td>{label}</td><td>{len(group)}</td><td>{seconds('ttft_ms'):.3f} s</td>"
                    f"<td>{seconds('last_ms'):.3f} s</td><td>{slow:.3f} s</td></tr>")
    return """<h2>How long did the user wait?</h2>
    <p>Each request counts once. Short tool calls and longer answers have very different completion times.
    The last three groups divide follow-ups by the length of the generated reply.</p>
    <div class="table"><table><thead><tr><th>Request</th><th>Count</th><th>Median first token</th>
    <th>Median last token</th><th>Slowest full reply</th></tr></thead><tbody>"""+"".join(rows)+"</tbody></table></div>"


def evidence(case, checks, turns):
    """Separate a correct reproducer from a failed fix. Account for requirement changes."""
    reproduced=set()
    accepted=None
    changed=False
    elapsed=0
    for i,(c,t) in enumerate(zip(checks,turns,strict=True)):
        elapsed+=t["last_ms"]+c.get("tool_ms",0)
        if c["task"] in ("Patch and test","Patch and run suite"):
            changed=True
        if not changed and not c["passed"] and (
            (case=="retry" and c["task"]=="Run tests" and c.get("tests"))
            or (case=="cursor" and c["task"].startswith("Test ") and c.get("result"))
        ):
            reproduced.add(i)
        if not c["passed"] or not t["eos"] or accepted is not None:
            continue
        if ((case=="retry" and changed and len(c.get("tests",[]))==10 and i<5)
            or (case=="cursor" and c["task"]=="Patch and run suite")
            or (case in ("ledger","rollout") and c["task"]=="Revised suite")
            or (case=="transfers" and c["task"]=="Per-stream SQL")):
            accepted=(i+1,elapsed/1000)
    return reproduced,accepted


def card(run, index=None, turns=None):
    if not run.replace("-","").replace("_","").isalnum():
        raise ValueError("invalid label")
    report = summary(run,persist=False)
    if turns is not None:
        turns.extend(report["turns"])
    checks = json.loads((Path("results")/run/"checks.json").read_text(encoding="utf-8"))
    inputs = Path("results")/(run+"-inputs")
    intro = (inputs/"turn-0.txt").read_text(encoding="utf-8")
    last_result = max(inputs.glob("result-*.txt"),key=lambda p:int(p.stem.split("-")[-1]))
    question = last_result.read_text(encoding="utf-8").rsplit("\nUser follow-up\n",1)[-1]
    history=""
    if (inputs/"case.txt").exists() and (inputs/"case.txt").read_text()=="reopen":
        last=int(last_result.stem.split("-")[-1])
        prior=[]
        for j in range(last-3,last+1):
            prior.append("Agent\n"+(inputs/f"action-{j}.txt").read_text(encoding="utf-8"))
            if j<last:
                prior.append("Tool and user\n"+(inputs/f"result-{j}.txt").read_text(encoding="utf-8"))
        history="\n\n".join(prior)+"\n\nUser\n"
    path = Path("results")/run/"review.txt"
    note = "<p><b>Answer review</b> "+escape(path.read_text(encoding="utf-8"))+"</p>" if path.exists() else ""
    case_file=inputs/"case.txt"
    case=case_file.read_text().strip() if case_file.exists() else run.split("-")[1] if "-" in run else run
    reproduced,accepted=evidence(case,checks,report["turns"])
    if case in ("rollout","ledger"):
        revised=[(i,c) for i,c in enumerate(checks) if c["task"]=="Revised suite"]
        idx,last=revised[-1]
        status=last["passed"] and report["turns"][idx]["eos"]
        outcome="passed" if status else "failed or incomplete"
        note=f"<p><b>Last revised patch</b> · {outcome}. The written handoff is evaluated separately.</p>"+note
    if accepted:
        num,seconds=accepted
        note+=f"<p><b>First passing {('per-stream query' if case=='transfers' else 'full suite')}</b> on turn {num} after {seconds:.2f} s of requests and tool work. Excludes model loading and time between requests.</p>"
    rows, answers = [], []
    count = {3:"three",5:"five"}[len(checks)-1]
    long_replies = [t for t in report["turns"] if t["visible"] >= 256]
    if long_replies:
        pooled = 1000*sum(t["visible"]-1 for t in long_replies)/sum(t["last_ms"]-t["ttft_ms"] for t in long_replies)
        long_summary = f'{pooled:.1f} tok/s over {len(long_replies)} replies of at least 256 tokens'
    else:
        long_summary = "No reply reached 256 tokens"
    tool_ms = sum(c.get("tool_ms",0) for c in checks)
    for turn, check in zip(report["turns"],checks,strict=True):
        i = turn["turn"]
        response = (Path("results")/run/f"answer-{i}.txt").read_text(encoding="utf-8")
        message = (intro+"\n\n[Source investigation omitted here. See the manifest below.]\n\n"+history+question
                   if i==0 else (inputs/f"turn-{i}.txt").read_text(encoding="utf-8"))
        task = escape(check["task"])
        cues = task.endswith(" cues")
        color = "ok" if check["passed"] else "flag"
        verdict = ("Matched" if check["passed"] else "Review") if cues else ("Passed" if check["passed"] else "Failed")
        if i in reproduced:
            verdict,color="Reproduced","ok"
        if not turn["eos"]:
            verdict, color = "Capped","flag"
        tps = turn["visible_tps"]
        short = " †" if turn["visible"]<64 else ""
        preview = f'{turn["token32_ms"]/1000:.3f} s' if turn["token32_ms"] is not None else "—"
        rows.append(f"""<tr><td>{i+1} · {task}</td><td>{turn['input']:,}</td><td>+{turn['added']:,}</td>
         <td>{turn['visible']:,}</td><td>{turn['ttft_ms']/1000:.3f} s</td>
         <td>{preview}</td><td class="finish" style="--first:{100*turn['ttft_ms']/turn['last_ms']:.3f}%">{turn['last_ms']/1000:.3f} s</td><td>
         <div class="bar" style="--pct:{min(tps/3,100):.2f}%">{tps:.1f}{short}</div></td>
         <td>{turn['gap_p95_ms']:.1f} ms</td><td>{turn['max_gap_ms']:.1f} ms</td><td>{turn['expert_bytes']/1e9:.2f} GB</td><td>{turn['kv_bytes']/1e9:.2f} GB</td>
         <td class="{color}">{verdict}</td></tr>""")
        answers.append(f"""<details><summary>Turn {i+1} · {task}</summary>
        <small>User and tool input</small><pre class="input">{escape(message)}</pre>
        <small>Generated answer</small><pre>{escape(response)}</pre><small>Scoring</small><pre class="result">{escape(json.dumps(check,indent=2))}</pre></details>""")
    title = {"wheels":"Stale wheels on the build mirror","pytest":"Missing pytest cleanup failures","hot":"Would evicting rare experts actually help?","ledger":"Invoice corrections after the importer fix","rollout":"Should a 309 tok/s screenshot turn CI green?","transfers":"Where did 886 MB go?","retry":"Duplicate uploads and a throttled CI mirror","cursor":"Missing events in the audit export","archive":"Diagnostic bundle repair","report":"Reporting bug","async":"Shared request cancellation","cache":"Expert cache review","release":"Release decision","invoices":"Spreadsheet import incident","reopen":"Reopened finance ticket"}.get(case,escape(run))
    if case in ("ledger","rollout","hot"):
        # File reads are represented in the manifest. Show the conversational
        # exchanges between them, including prior mistakes and corrections.
        groups={item["group"] for item in json.loads((inputs/"manifest.json").read_text(encoding="utf-8"))}
        thread=[]
        last=int(last_result.stem.split("-")[-1])
        for k in range(last+1):
            if k in groups:
                continue
            action=(inputs/f"action-{k}.txt").read_text(encoding="utf-8")
            reply=(inputs/f"result-{k}.txt").read_text(encoding="utf-8")
            thread.append("<small>Earlier model reply</small><pre>"+escape(action)+"</pre>")
            if k<last:
                thread.append("<small>Tool or user feedback</small><pre class='input'>"+escape(reply)+"</pre>")
        note+='<details><summary>Earlier conversation before timing started</summary>'+"".join(thread)+"</details>"
    if case=="hot":
        title+=f' · {report["protected_per_layer"]} protected per layer'
        note += "<p>Resumed fourteen earlier model replies. The user supplies two historical reports during this conversation. These free-form answers need human review.</p>"
    if case in ("rollout","ledger"):
        note += "<p>Resumed eight real replies. The user changes the requirements after the first patch. Only the revised tests count toward time to a working fix. Diagnosis and handoff cues require review.</p>"
    if case=="transfers":
        note += "<p>Resumed a previous cache review with four earlier model answers. SQL is checked on real Nsight copy records and four edge cases, including empty and device-only traces.</p>"
    if case=="retry":
        title += " · Fenced JSON accepted" if (inputs/"accept-fence.txt").is_file() else " · Strict JSON"
        status=checks[-1]
        note += "<p><b>HTTP replay</b> · Reproduced before editing " + ("yes" if status["reproduced"] else "no")
        note += " · Final policy passed all ten cases " + ("yes" if status["verified"] else "no") + ".</p>"
        note += "<p>The user adds HEAD support after the third call. Tests parse local HTTP responses and record intended delays without sleeping or contacting a server.</p>"
    if case=="cursor":
        status = checks[-1]
        note += '<p><b>SQLite test results</b> · Original bug reproduced by the agent ' + ("yes" if status["reproduced"] else "no")
        note += ' · Final predicate passed the suite ' + ("yes" if status["verified"] else "no") + '.</p>'
        note += '<p>Each test verdict describes the code at that moment. A failing test before an edit can reproduce the reported bug.</p>'
    if case=="archive":
        title += " · file preview" if (inputs/"preview-v2.txt").is_file() else " · original runner"
    modes = ["Grouped draft" if report["group_draft"] else "Original draft",
             "Batched known input" if report["known_input"] else "Standard verifier input"]
    if report["skip_uncertain"]:
        modes.append(f'Adaptive draft bypass ({report["bypassed"]:,} skips)')
    if report["host_six"]:
        modes.append("CPU-packed Q6")
    if report["split_fill"]:
        modes.append("Overlapping expert transfers")
    if report.get("prompt_experts"):
        modes.append("Specialized Q4 and Q5 prefill experts")
    if report.get("share_head"):
        modes.append(f'Shared output matrix · {report["draft_rows"]:,} draft rows')
    if report.get("signed_down"):
        modes.append("Signed Q6 down projection")
    if report.get("finish_down"):
        modes.append("Warp reductions for down projections")
    if report.get("finish_gate"):
        modes.append("Joint Q4 gate sums")
    if report.get("finish_panel"):
        modes.append("Warp reductions for joint Q8 projections")
    if report.get("tile_norm"):
        modes.append("Tiled residual normalization")
    if report.get("group_three"):
        modes.append("Three-position expert groups")
    if report.get("shift_gate"):
        modes.append("Shifted gate products")
    if report.get("tile_head"):
        modes.append("Tiled vocabulary projection")
    if report.get("row_q8"):
        modes.append("Row-wise Q8 projections")
    if report.get("score_panel"):
        modes.append("QSA index panels")
    if report.get("route_panel"):
        modes.append("Batched router scores")
    if report.get("panel_down"):
        modes.append("Shared expert down projections")
    if report.get("rotate_state"):
        modes.append("Alternating DeltaNet state buffers")
    if report.get("queue_replay"):
        modes.append("Target replay queued during drafting")
    if report.get("lane_selector"):
        modes.append("SIMD draft scoring")
    if report.get("wide_q4"):
        modes.append("Eight-row Q4 prefill expert tiles")
    if report.get("draw_weight"):
        modes.append(f'Draw-aware verification weight {report["draw_weight"]:g}')
    if report.get("residual_q8"):
        modes.append("Grouped Q8 residual and shared expert projections")
    if report.get("pair_routes"):
        modes.append("Paired prefill expert routes")
    if report.get("narrow_q8"):
        modes.append("Single-position Q8 input projections")
    if report.get("tail_skip"):
        modes.append(f'Unused draft confidence ({report["bypassed"]:,} skips)')
    if report.get("zip_down"):
        modes.append("Four-route expert down projections")
    if report.get("zip_q8"):
        modes.append("Four-position Q8 attention projections")
    if report.get("shape_q8"):
        modes.append("Specialized Q8 prefill projections")
    if report.get("pack_mix"):
        modes.append("Packed residual mix for verifier projections")
    if report.get("pack_output"):
        modes.append("Direct packed DeltaNet and attention outputs")
    if report.get("warp_combine"):
        modes.append("Warp reduction for sparse attention peaks")
    if report.get("split_pages"):
        modes.append("Layer-specific prompt KV page budgets")
    if report.get("vector_gate"):
        modes.append("Vector loads for wide expert gates")
    if report.get("short_gate"):
        modes.append("Specialized gate kernels for one to three positions")
    if report.get("prime_graphs"):
        modes.append("CUDA graphs prepared during expert placement")
    if report.get("direct_journal"):
        modes.append("Direct DeltaNet journal writes")
    if report.get("mix_rows"):
        modes.append("Batched residual gates")
    if report.get("ple_rows"):
        modes.append("Batched PLE projections")
    if report.get("future_kv"):
        modes.append("Prefill staging in unused KV rows")
    if report.get("code_vocab"):
        rule = "Source-ranked" if report.get("source_ranks") else "Code-aware"
        modes.append(f'{rule} proposal table · {report["draft_rows"]:,} rows')
    if report.get("cold_gate"):
        modes.append("Fused cold expert staging")
    if report.get("cold_separate"):
        modes.append("Concurrent resident and missing gates")
    if report.get("row_aging"):
        modes.append("Age experts per processed row")
    if report.get("route_trace"):
        modes.append("Expert route capture enabled")
    if report.get("tensor_window"):
        modes.append("TF32 draft attention")
    if report.get("signed_head"):
        modes.append("Signed Q6 output head")
    if report.get("draft_tiles"):
        modes.append("BF16 Tensor Core draft")
    if report.get("bias_gate"):
        modes.append("Fused Q4/Q5 minimum decoding")
    if report.get("lane_mixer"):
        modes.append("Vectorized residual projections")
    if report.get("multi_row"):
        modes.append("Four output rows per expert warp")
    if report.get("interleave_gate"):
        modes.append("Interleaved shared expert")
    if report.get("page_filter"):
        modes.append("Parallel attention page filtering")
    if report.get("single_gate"):
        modes.append("Paired scalar gate and up")
    if report.get("single_overlap"):
        modes.append("Overlapping scalar fills")
    if report.get("static_q8"):
        modes.append("Specialized prefill projections")
    if report["joint_panels"]:
        modes.append("Grouped attention and DeltaNet projections")
    if report["byte_gate"]:
        modes.append("Packed scale extraction")
    if report["draft_workspace"]:
        modes.append("Shared prompt workspace")
    if report["width_ms"]:
        costs = zip((1, 2, 3, 4, 6, 8), map(float, report["width_ms"].split(",")), strict=True)
        entries = [f"{width} at {ms:g} ms" for width, ms in costs if ms]
        modes.append("Verification cost estimates by width · " + ", ".join(entries))
    if report["marginal_rate"]:
        modes.append(f'Marginal cost at {report["marginal_rate"]:g} tok/s')
    wait, reply = report["followup_wait_s"], report["followup_reply_s"]
    accept = report["draft_acceptance"]
    acceptance = f"{accept:.1%}" if accept is not None else "No proposals"
    flagged = sum((not c["passed"] and i not in reproduced) or not t["eos"] for i,(t,c) in enumerate(zip(report["turns"],checks,strict=True)))
    warnings = f'{flagged} capped or need review' if flagged else 'No cap or unresolved check'
    if index is not None:
        if case in ("ledger","rollout"):
            warnings="Last patch "+outcome+" · "+warnings
        index.append(f"""<button type="button" onclick="document.getElementById('run-{run}').focus()">
          <b>{title}</b><small>{escape(run)} · {report['input_tokens']:,} input tokens</small>
          <span>{report['turns'][0]['ttft_ms']/1000:.1f} s to first token &nbsp;·&nbsp; {report['pooled_visible_tps']:.1f} tok/s</span>
          <span>{report['followup_ttft_median_ms']/1000:.2f} s median follow-up wait</span>
          <span>{wait+reply:.2f} s for {count} follow-ups</span>
          <span class="{'flag' if flagged else 'ok'}">{warnings}</span></button>""")
    return f"""<article id="run-{run}" tabindex="-1">
    <small>{report['source_files']} source files &nbsp; / &nbsp; {report['input_tokens']:,} → {report['turns'][-1]['occupied']:,} occupied tokens</small>
    <h2>{title}</h2>
    <p><small>{escape(run)} · {' · '.join(modes)} · {report["expert_capacity"]:,} resident experts · {report["protected_per_layer"]} protected per layer · {"Paged prefix" if report["window_kv"] else "GPU-resident KV"}</small></p>
    <div class="metrics"><b>{report['pooled_visible_tps']:.1f} tok/s</b> pooled generation &nbsp; · &nbsp;
    <b>{report['prefill_s']:.1f} s</b> fresh prefill &nbsp; · &nbsp;
    <b>{report['wall_s']:.1f} s</b> whole session &nbsp; · &nbsp;
    <b>{report['all_visible']:,}</b> visible tokens</div>
    <p class="traffic"><b>{long_summary}</b> · {tool_ms:.1f} ms recorded in local tool handlers</p>
    <p class="traffic">Draft acceptance <b>{acceptance}</b> ·
    Visible intervals per verification round <b>{report["visible_intervals_per_round"]:.2f}</b>
    · Expert and KV demand <b>{(report["demand_expert_bytes"]+report["kv_fill_bytes"])/1e9:.2f} GB</b></p>
    <div class="table"><table><thead><tr><th>Check</th><th>Input</th><th>New</th><th>Output</th><th>First token</th><th>32nd token</th><th>Last token</th><th>Visible tok/s</th><th>p95 gap</th><th>Longest gap</th><th>Experts</th><th>KV</th><th>Result</th></tr></thead>
    <tbody>{''.join(rows)}</tbody></table></div>
    <p class="traffic">Median follow-up to first token <b>{report["followup_ttft_median_ms"]/1000:.3f} s</b>
    · Follow-ups including input processing <b>{report["followup_request_tps"]:.1f} tok/s</b>
    · Whole process <b>{report["end_to_end_tps"]:.1f} tok/s</b></p>
    <p class="traffic">Across {count} follow-ups the engine spent <b>{wait:.2f} s</b> getting to first tokens
    and <b>{reply:.2f} s</b> streaming the rest. Total request time <b>{wait+reply:.2f} s</b>.</p>
    <div class="split" aria-hidden="true" style="--wait:{100*wait/(wait+reply):.3f}%"></div>
    <small><span style="color:#924610">■ First token</span> &nbsp; <span style="color:#00756b">■ Streaming</span></small>
    {note}
    {''.join(answers)}
    <footer><a href="{run}/agent.json">Measurements</a> · <a href="{run}/turns.csv">CSV</a> · <a href="{run}-inputs/manifest.json">Source manifest</a> · <a href="{run}/log.txt">Engine log</a></footer></article>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",default="agent15.html")
    parser.add_argument("--mixed",action="store_true",help="label a gallery of sessions from different builds")
    parser.add_argument("runs",nargs="+")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+\.html",args.output):
        parser.error("use a local report filename")
    index = []
    turns=[]
    cards = "".join(card(run,index,turns) for run in args.runs)
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Qwen4 · Agent sessions</title><style>
body{max-width:1140px;margin:auto;padding:3vw;background:#f4f6f7;color:#182b38;font:16px/1.5 system-ui}
nav{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(min(270px,100%),1fr))}
button{font:inherit;text-align:left;padding:12px;border-radius:8px;color:inherit;cursor:pointer;background:white;border:1px solid #b5c9d0}
button:hover,button:focus-visible{border-color:#00756b;background:#edf9f7}button small,button span{display:block}button span{font-size:14px}
.finish{background:linear-gradient(to right,#b7611f var(--first),#00756b var(--first)) bottom/100% 3px no-repeat}
article{scroll-margin-top:15px;margin:26px 0;padding:24px;background:white;border:1px solid #d8e0e2;border-radius:12px}
small{color:#416272;font-weight:600}h2{margin:.2em 0}h1{margin:.25em 0}a,.ok{color:#00756b}
.flag{color:#a13f0d}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
.table{overflow:auto;margin:20px 0}th,td{font-size:14px;white-space:nowrap;text-align:right;border-bottom:1px solid #dbe5ea;padding:10px 7px}
th:first-child,td:first-child{text-align:left}th{color:#567079}summary{cursor:pointer;font-weight:600;color:#22567d;padding:6px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:14px;padding:14px;background:#f3f6fa}.result{background:#edf5f3}.input{background:#fff8e8}.traffic{font-size:14px}
.bar{min-width:95px;background:linear-gradient(to right,#b3e9de var(--pct),#f1f4f5 var(--pct));padding:2px 6px}
.split{height:12px;border-radius:6px;background:linear-gradient(to right,#b7611f var(--wait),#00756b var(--wait))}
footer{margin-top:16px;font-size:14px}</style>
<small>RTX 3090 &nbsp; / &nbsp; UD-Q4_K_XL &nbsp; / &nbsp; Custom CUDA engine</small>
<h1>Long-context agent sessions</h1>
<p>Each process starts with a scripted investigation and distinct source files. Live replies share the growing history.
The clock starts at each request, after model loading and any tool work. The 32nd token column shows how soon a few lines appear. A dash means the reply ended earlier. The line under each last-token time splits the wait into
<span style="color:#924610">input to first token</span> and <span style="color:#00756b">streaming</span>.
Whole-session time includes loading, tool feedback and shutdown.</p>
<p>Visible rates use the time between first and last tokens. Experts and KV count requested weight and attention page bytes during each turn.
Open any answer to see its checks. Cue matches are text or syntax checks and require human review.
Rates marked † use fewer than 64 output tokens and can fluctuate sharply.</p>"""
    if args.mixed:
        page += """<p><b>Workload gallery</b> · These sessions span multiple builds. Compare timing only with a run on the same history. Check each answer and tool result before judging the speed.</p>"""
    if len(args.runs)>2 and not args.mixed:
        page+=waits(turns)
    (Path("results")/args.output).write_text(page+'<nav aria-label="Jump to session">'+"".join(index)+'</nav>'+cards+"</html>",encoding="utf-8")
