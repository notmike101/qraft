"""Validate session growth and calculate rates from visible token timestamps."""
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys


def summary(name, *, persist=True):
    if not __debug__ or not re.fullmatch("[a-zA-Z0-9_-]+",name):
        raise ValueError("use a run label and enable assertions")
    root = Path("results")/name
    meta = json.loads((root/"identity.json").read_text())
    assert meta["code"]==0 and "--profile" not in meta["args"]
    assert hashlib.sha256(Path(meta["args"][0]).read_bytes()).hexdigest()==meta["sha256"]
    inputs = Path(meta["args"][meta["args"].index("--agent-session")+1])
    files = json.loads((inputs/"manifest.json").read_text(encoding="utf-8"))
    assert len(set(f["sha256"] for f in files))==len(files)
    checks = json.loads((root/"checks.json").read_text(encoding="utf-8"))
    text = "".join((root/f"answer-{i}.txt").read_text(encoding="utf-8")+"\n" for i in range(len(checks)))
    assert text==(root/"out.txt").read_text(encoding="utf-8",errors="replace")
    lines = (root/"log.txt").read_text().splitlines()

    def values(prefix):
        return [dict(re.findall(r"(\w+)=([\w.]+)",l)) for l in lines if l.startswith(prefix)]

    def series(prefix,cast):
        return [list(map(cast,l.split()[1:])) for l in lines if l.startswith(prefix+" ")]

    move, = values("relocate ")
    pool, = values("expert_cache ")
    sweep, = values("sweep_space=")
    prompt, = values("agent_tokens=")
    load, = values("diagnostic=")
    cold, = values("prefill_ms=")
    cap = int(prompt["cap"])
    n = int(prompt["agent_tokens"])
    pre = float(cold["prefill_ms"])
    assert n + int(prompt["reserve"])<=cap<=262144
    turns = []
    frontier = prev = 0
    kv = values("kv_misses=")
    has_window = "--window-kv" in meta["args"]
    expected_runs = 6 if (inputs/"case.txt").is_file() and (inputs/"case.txt").read_text() in ("cursor","retry","rollout","ledger","wheels") else 4
    assert int(meta["args"][meta["args"].index("--runs")+1])==expected_runs
    skip_rows = values("skip_draft=")
    assert len(skip_rows)==(expected_runs if "--skip-uncertain" in meta["args"] else 0)
    assert len(kv)==(expected_runs if has_window else 0)
    tails = values("tail_skips ")
    assert len(tails)==(expected_runs if "--tail-skip" in meta["args"] else 0)
    assert not (tails and skip_rows)
    for i,step in enumerate(tails):
        assert int(step["run"])==i and int(step["count"])>=0 and float(step["elapsed_ms"])>=0
    rows = zip(values("run="),values("cached="),values("agent_done="),values("bank_steps="),
               series("visible_ms",float),series("generated_ids",int),checks,strict=True)
    for i,(r,state,end,bank,times,ids,check) in enumerate(rows):
        assert i==int(r["run"])==int(end["agent_done"])
        visible = int(r["visible"])
        assert len(times)==len(ids)==visible>=2
        assert all(0<=x<248320 for x in ids)
        assert abs(times[0]-float(r["ttft_ms"]))<.001
        assert int(r["seed"])==16+i
        assert int(r["accepted"])<=int(r["proposals"])
        if not int(r["eos"]):
            assert visible==int(meta["args"][meta["args"].index("--max-new")+1])
        gaps = [b-a for a,b in zip(times,times[1:])]
        assert min(gaps)>=0 and not ({248044,248046}&set(ids))
        elapsed = times[-1]-times[0]
        rate = 1000*(visible-1)/elapsed
        assert abs(rate-float(r["gen_tps"]))<.001
        assert int(state["cached"])==frontier
        occupied = int(end["occupied"])
        start = occupied-visible
        assert start==frontier+int(state["evaluated"])
        assert (start>prev if i else start==n) and occupied<=n+int(prompt["reserve"])
        added = start-prev
        frontier,prev = int(end["frontier"]),occupied
        assert occupied-frontier in (0,1)
        assert int(r["free"])>=640*2**20
        kv_bytes = int(kv[i]["kv_link_bytes"]) if kv else 0
        assert kv_bytes==(8192*int(kv[i]["kv_misses"]) if kv else 0)
        turns.append(dict(turn=i,task=check["task"],passed=check["passed"],input=start,added=added,
                          cached=int(state["cached"]),occupied=occupied,visible=visible,eos=bool(int(r["eos"])),
                          token32_ms=times[31] if visible>=32 else None,
                          bypassed=(int(tails[i]["count"]) if tails else
                                    int(skip_rows[i]["skip_draft"]) if skip_rows else 0),
                          ttft_ms=times[0],last_ms=times[-1],visible_tps=rate,request_tps=1000*visible/times[-1],
                          gap_p95_ms=statistics.quantiles(gaps,n=20,method="inclusive")[18] if len(gaps)>1 else gaps[0],
                          max_gap_ms=max(gaps),accepted=int(r["accepted"]),proposed=int(r["proposals"]),
                          kv_bytes=kv_bytes,misses=int(bank["misses"]),rounds=int(r["rounds"]),
                          expert_bytes=int(bank["link_bytes"]),free_MiB=int(r["free"])/2**20))
    assert len(turns)==expected_runs
    expected = [(t["input"]-t["cached"]-1)//8*8 for t in turns[1:]]
    known = [int(row["known_rows"]) for row in values("known_rows=")]
    assert known==([n for n in expected if n>0] if "--known-input" in meta["args"] else [])
    if has_window:
        window, = values("prompt_kv ")
        limits = values("paged_prompt_tokens=")
        assert len(limits) <= 1
        paged = int(limits[0]["paged_prompt_tokens"]) if limits else 150000
        assert 150000 <= paged <= min(n,192000) and paged % 4 == 0
        pinned = paged * 8 * 2048
        assert int(window["pinned"])==pinned and int(window["reclaimed"])==pinned-96000*8192
    def samples(file):
        with (root/file).open() as f:
            return list(csv.DictReader(f,skipinitialspace=True))
    host,gpu,wddm = map(samples,("host.csv","gpu.csv","wddm.csv"))
    assert host and gpu and wddm
    rx = [float(h["gpu_rx_KiBs"])/1024 for h in host if h["gpu_rx_KiBs"]]
    active = [g for g in gpu if float(g["utilization.gpu [%]"])>=80]
    assert active
    result = dict(name=name,source_files=len(files),input_tokens=n,cap=cap,
                  load_ms=float(load["load_ms"]),prefill_s=pre/1000,prefill_tps=n*1000/pre,
                  median_active_watts=statistics.median(float(g["power.draw [W]"]) for g in active),
                  active_links=sorted({(g["pcie.link.gen.current"],g["pcie.link.width.current"]) for g in active}),
                  followup_ttft_median_ms=statistics.median(t["ttft_ms"] for t in turns[1:]),
                  end_to_end_tps=sum(t["visible"] for t in turns)/meta["wall"],
                  followup_request_tps=1000*sum(t["visible"] for t in turns[1:])/sum(t["last_ms"] for t in turns[1:]),
                  expert_capacity=int(pool["capacity"]),protected_per_layer=int(pool["keep"]),
                  prefill_sweep_bytes=int(sweep["sweep_bytes"]),relocation_bytes=int(move["host"]),
                  host_six="--host-six" in meta["args"],split_fill="--split-fill" in meta["args"],
                  skip_uncertain=bool(skip_rows),bypassed=sum(t["bypassed"] for t in turns),
                  page_filter="--page-filter" in meta["args"],
                  share_head="--share-head" in meta["args"],draft_rows=int(meta["args"][meta["args"].index("--vocab")+1]),
                  signed_down="--signed-down" in meta["args"],
                  finish_down="--finish-down" in meta["args"],
                  finish_gate="--finish-gate" in meta["args"],
                  finish_panel="--finish-panel" in meta["args"],
                  tile_norm="--tile-norm" in meta["args"],
                  group_three="--group-three" in meta["args"],
                  shift_gate="--shift-gate" in meta["args"],
                  tile_head="--tile-head" in meta["args"],
                  row_q8="--row-q8" in meta["args"],
                  score_panel="--score-panel" in meta["args"],
                  route_panel="--route-panel" in meta["args"],
                  panel_down="--panel-down" in meta["args"],
                  rotate_state="--rotate-state" in meta["args"],
                  future_kv="--future-kv" in meta["args"],
                  ple_rows="--ple-rows" in meta["args"],
                  mix_rows="--mix-rows" in meta["args"],
                  queue_replay="--queue-replay" in meta["args"],
                  prime_graphs="--prime-graphs" in meta["args"],
                  short_gate="--short-gate" in meta["args"],
                  vector_gate="--vector-gate" in meta["args"],
                  split_pages="--split-pages" in meta["args"],
                  wide_q4="--wide-q4" in meta["args"],
                  draw_weight=float(meta["args"][meta["args"].index("--draw-weight")+1]) if "--draw-weight" in meta["args"] else None,
                  tail_skip="--tail-skip" in meta["args"],
                  residual_q8="--residual-q8" in meta["args"],
                  narrow_q8="--narrow-q8" in meta["args"],
                  pair_routes="--pair-routes" in meta["args"],
                  route_window="--route-window" in meta["args"],
                  four_chunks="--four-chunks" in meta["args"],
                  fused_panel="--fused-panel" in meta["args"],
                  six_chunks="--six-chunks" in meta["args"],
                  drain_sweep="--drain-sweep" in meta["args"],
                  fold_q8="--fold-q8" in meta["args"],
                  compact_down="--compact-down" in meta["args"],
                  lean_reserve="--lean-reserve" in meta["args"],
                  quad_gate="--quad-gate" in meta["args"],
                  q6_blocks="--q6-blocks" in meta["args"],
                  pack_norm="--pack-norm" in meta["args"],
                  quad_index="--quad-index" in meta["args"],
                  prefill_select="--prefill-select" in meta["args"],
                  prompt_taps="--prompt-taps" in meta["args"],
                  lane_delta="--lane-delta" in meta["args"],
                  lane_delta_64="--lane-delta-64" in meta["args"],
                  fold_q6="--fold-q6" in meta["args"],
                  fold_mixer="--fold-mixer" in meta["args"],
                  inject_mixer="--inject-mixer" in meta["args"],
                  paired_experts=(meta["args"][meta["args"].index("--paired-experts")+1]
                                  if "--paired-experts" in meta["args"] else "off"),
                  eight_chunks="--eight-chunks" in meta["args"],
                  stream_narrow="--stream-narrow" in meta["args"],
                  ten_chunks="--ten-chunks" in meta["args"],
                  reuse_prefill="--reuse-prefill" in meta["args"],
                  parity_prompt="--parity-prompt" in meta["args"],
                  signed_prompt="--signed-prompt" in meta["args"],
                  bounded_values="--bounded-values" in meta["args"],
                  prompt_filter="--prompt-filter" in meta["args"],
                  sweep_tail="--sweep-tail" in meta["args"],
                  join_draft="--join-draft" in meta["args"],
                  stage_draft="--stage-draft" in meta["args"],
                  quad_values="--quad-values" in meta["args"],
                  pair_values="--pair-values" in meta["args"],
                  triple_gate="--triple-gate" in meta["args"],
                  retire_prefill="--retire-prefill" in meta["args"],
                  q8_pairs="--q8-pairs" in meta["args"],
                  group_delta="--group-delta" in meta["args"],
                  eight_heads="--eight-heads" in meta["args"],
                  host_overlap="--host-overlap" in meta["args"],
                  host_workers=(int(meta["args"][meta["args"].index("--host-workers")+1])
                                if "--host-workers" in meta["args"] else 0),
                  min_free_vram_mib=(int(meta["args"][meta["args"].index("--min-free-vram-mib")+1])
                                     if "--min-free-vram-mib" in meta["args"] else 640),
                  min_free_ram_mib=(int(meta["args"][meta["args"].index("--min-free-ram-mib")+1])
                                    if "--min-free-ram-mib" in meta["args"] else 16384),
                  zip_down="--zip-down" in meta["args"],
                  zip_q8="--zip-q8" in meta["args"],
                  shape_q8="--shape-q8" in meta["args"],
                  pack_mix="--pack-mix" in meta["args"],
                  pack_output="--pack-output" in meta["args"],
                  warp_combine="--warp-combine" in meta["args"],
                  direct_journal="--direct-journal" in meta["args"],
                  lane_selector="--lane-selector" in meta["args"],
                  code_vocab="--code-vocab" in meta["args"],
                  source_ranks="--source-ranks" in meta["args"],
                  cold_gate="--cold-gate" in meta["args"],
                  cold_separate="--cold-separate" in meta["args"],
                  phase_aging="--phase-aging" in meta["args"],
                  row_aging="--row-aging" in meta["args"],
                  route_trace="--audit-experts" in meta["args"],
                  tensor_window="--tensor-window" in meta["args"],
                  signed_head="--signed-head" in meta["args"],
                  draft_tiles="--draft-tiles" in meta["args"],
                  bias_gate="--bias-gate" in meta["args"],
                  lane_mixer="--lane-mixer" in meta["args"],
                  multi_row="--multi-row" in meta["args"],
                  interleave_gate="--interleave-gate" in meta["args"],
                  prompt_experts="--prompt-experts" in meta["args"],
                  single_gate="--single-gate" in meta["args"],
                  single_overlap="--single-overlap" in meta["args"],
                  static_q8="--static-q8" in meta["args"],
                  joint_panels="--joint-panels" in meta["args"],
                  byte_gate="--byte-gate" in meta["args"],
                  draft_workspace="--draft-workspace" in meta["args"],
                  width_ms=meta["args"][meta["args"].index("--width-ms")+1] if "--width-ms" in meta["args"] else None,
                  marginal_rate=float(meta["args"][meta["args"].index("--marginal-rate")+1]) if "--marginal-rate" in meta["args"] else None,
                  group_draft="--group-draft" in meta["args"],known_input="--known-input" in meta["args"],
                  visible_intervals_per_round=sum(t["visible"]-1 for t in turns)/sum(t["rounds"] for t in turns),
                  draft_acceptance=sum(t["accepted"] for t in turns)/sum(t["proposed"] for t in turns)
                      if any(t["proposed"] for t in turns) else None,
                  followup_wait_s=sum(t["ttft_ms"] for t in turns[1:])/1000,
                  followup_reply_s=sum(t["last_ms"]-t["ttft_ms"] for t in turns[1:])/1000,
                  window_kv=has_window,kv_fill_bytes=sum(t["kv_bytes"] for t in turns),
                  kv_backing_bytes=int(values("prompt_kv ")[0]["pinned"]) if kv else 0,
                  demand_expert_bytes=sum(t["expert_bytes"] for t in turns),
                  expert_misses=sum(t["misses"] for t in turns),
                  min_reported_free_MiB=min(t["free_MiB"] for t in turns),
                  wall_s=meta["wall"],all_visible=sum(t["visible"] for t in turns),
                  pooled_visible_tps=1000*sum(t["visible"]-1 for t in turns)/sum(t["last_ms"]-t["ttft_ms"] for t in turns),
                  min_host_free_GiB=min(int(h["system_available"]) for h in host)/2**30,
                  peak_rx_MiBs=max(rx,default=None),peak_gpu_MiB=max(int(g["memory.used [MiB]"]) for g in gpu),
                  wddm_samples=len(wddm),peak_dedicated_MiB=max(int(d["dedicated"]) for d in wddm)/2**20,
                  peak_shared_MiB=max(int(d["shared"]) for d in wddm)/2**20,
                  prompt_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(inputs.glob("*.txt"))})
    print(json.dumps({k:v for k,v in result.items() if k!="prompt_sha256"},indent=2))
    result["turns"]=turns
    if not persist:
        return result
    (root/"agent.json").write_text(json.dumps(result,indent=2))
    with (root/"turns.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=turns[0])
        writer.writeheader()
        writer.writerows(turns)
    return result


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    for run in sys.argv[1:]:
        summary(run)
