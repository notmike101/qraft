"""Generate a 150K comparison with selectable metrics from verified runs."""
import json
import sys
from pathlib import Path
from statistics import mean, median
from compare150 import read, summary
from matrix_compare150 import pair
from spec_report import BASE, GOAL, trace, pooled

if not __debug__:
    raise RuntimeError("Enable assertions")
ROOT = Path("results")
COLLECTION = [
    ("v4-slim", "Frozen control", "150k.html"),
    ("v9-fused", "Batched routing", "v9-fused.html"),
    ("v10-loan", "Sparse attention and larger sweeps", "v10-loan.html"),
    ("v11-matrix", "CPU packing and residual projections", "v11-matrix.html"),
    ("v12-dense", "Batched BF16 and FP32 projections", "v12-dense.html"),
    ("v13-hotset", "Protected experts and batched routing", "v13-hotset.html"),
    ("v14-dual", "Batched expert projections and sampling", "v14-dual.html"),
    ("v16-group", "Grouped draft attention", "v16-group.html"),
    ("v17-live-split", "Overlapping expert transfers", "v17-live-split.html"),
    ("v18-live-width", "Adaptive verification widths", "v18-live-width.html"),
    ("v19-live-gate", "Packed expert scale extraction", "v19-live-gate.html"),
    ("v20-live-joint", "Grouped attention and DeltaNet projections", "v20-live-joint.html"),
    ("v21-live-pair", "Paired scalar experts and specialized prefill", "v21-live-pair.html"),
    ("v22-live-pages", "Parallel attention page selection", "v22-live-pages.html"),
    ("v23-live-inter", "Interleaved gates and specialized prompt experts", "v23-live-inter.html"),
    ("v25-live-multi", "Four expert output rows per warp", "v25-live-multi.html"),
    ("v26-live-share", "Shared output projection and larger expert cache", "v26-live-share.html"),
    ("v27-live-lanes", "Vectorized residual projections", "v27-live-lanes.html"),
    ("v28-live-bias", "Fused expert minimum decoding", "v28-live-bias.html"),
    ("v29-live-tiles", "BF16 Tensor Core draft", "v29-live-tiles.html"),
    ("v30-live-six", "Signed Q6 projections", "v30-live-six.html"),
    ("v32-live-window", "Warp sums and TF32 draft attention", "v32-live-window.html"),
    ("v33-live-reduce", "Q4 gate and Q8 panel reductions", "v33-live-reduce.html"),
    ("v37-live-norm", "Tiled residual normalization", "v37-live-norm.html"),
    ("v38-live-three", "Three-position expert groups", "v38-live-three.html"),
    ("v39-live-shift", "Shifted expert products", "v39-live-shift.html"),
    ("v40-live-tile", "Tiled vocabulary projection", "v40-live-tile.html"),
    ("v41-live-out", "Row-wise Q8 projections", "v41-live-out.html"),
    ("v42-live-qsa", "Shared sparse index keys", "v42-live-qsa.html"),
    ("v43-live-both", "Router and shared expert panels", "v43-live-both.html"),
    ("v44-live-split", "Concurrent resident and missing gates", "v44-live-split.html"),
    ("v45-live-source", "24,576 source-ranked draft rows", "v45-live-source.html"),
    ("v46-live-banks", "Rotate DeltaNet state and borrow future KV rows", "v46-live-banks.html"),
    ("v47-live-ple", "Batched PLE projections", "v47-live-ple.html"),
    ("v48-live-mix", "Batched residual gates", "v48-live-mix.html"),
    ("v49-live-linear", "Linear verification costs", "v49-live-linear.html"),
    ("v50-live-pipeline", "Queued replay and SIMD draft scoring", "v50-live-pipeline.html"),
    ("v51-live-journal", "Direct DeltaNet journal writes", "v51-live-journal.html"),
    ("v52-live-prime", "Graph setup during expert placement", "v52-live-prime.html"),
    ("v53-live-both", "Specialized short and vectorized wide gates", "v53-live-both.html"),
    ("v54-live-split", "Layer-specific KV page budgets", "v54-live-split.html"),
    ("v55-live-source", "26,624 source-ranked draft rows", "v55-live-source.html"),
    ("v56-live-edge", "Verification prices for the slowest replies", "v56-live-edge.html"),
    ("v57-live-packed", "Packed activations and sparse attention reduction", "v57-live-packed.html"),
]


def collect(limit):
    data = []
    matched = {}
    ref = ROOT / "v4-slim-fresh"
    for i, (tag, description, url) in enumerate(COLLECTION[:limit]):
        if i == 0:
            dirs = ["v4-slim-fresh", "v4-slim-repeat"]
            for d in dirs:
                summary(ROOT, d)
        else:
            dirs = [f"v4-{tag}-{s}" for s in "ab"]
            fingerprint, _ = pair(tag, compare_expert_traffic=False)
            # pair() still requires identical scheduling and fills across fresh processes.
            # Cross-policy comparisons preserve the prompt, all visible IDs and bytes below.
            extended = tag in {"v18-live-width","v19-live-gate","v20-live-joint","v21-live-pair","v22-live-pages","v23-live-inter","v25-live-multi","v27-live-lanes","v28-live-bias"}
            # The shared head changes proposal precision and widths. Keep the
            # same exact ID and byte checks across policies below.
            # Changing draft rows changes the width and expert request sequence.
            # The two starts must still agree, including their request counts.
            if tag in ("v55-live-source", "v56-live-edge"):
                # Changing the proposer or batch schedule must preserve the prompt, draws and text.
                def tokens(snapshot):
                    return [s for s in snapshot[0] if s.startswith(("generated_ids ", "prompt_ids "))]
                prior, group = ("source26", "edge") if tag == "v56-live-edge" else ("split-pages", "source26")
                assert tokens(fingerprint) == tokens(matched[prior])
                assert fingerprint[1] == matched[prior][1]
            elif tag == "v57-live-packed":
                group = "edge"
            elif tag == "v54-live-split":
                # Only the KV payload may differ across these schedules.
                # pair() compared both raw streams, including all fills.
                ids, rendered, work = fingerprint
                old_ids, old_text, old_work = matched["linear-widths"]
                assert ids == old_ids and rendered == old_text
                assert [w[:-1] for w in work] == [w[:-1] for w in old_work]
                group = "split-pages"
            elif tag in ("v49-live-linear", "v50-live-pipeline", "v51-live-journal", "v52-live-prime", "v53-live-both"):
                group = "linear-widths"
            elif tag in ("v45-live-source", "v46-live-banks", "v47-live-ple", "v48-live-mix"):
                group = "source-ranking"
            elif tag in ("v32-live-window", "v33-live-reduce", "v37-live-norm", "v38-live-three",
                       "v39-live-shift", "v40-live-tile", "v41-live-out", "v42-live-qsa", "v43-live-both",
                       "v44-live-split"):
                group = "window"
            elif tag in ("v29-live-tiles", "v30-live-six"):
                group = "tiled"
            else:
                group = "shared" if tag == "v26-live-share" else extended
            assert matched.setdefault(group, fingerprint) == fingerprint
            if group:
                assert len([line for line in fingerprint[0] if line.startswith("widths_123468 ")]) == 6
            assert "streams >=300" in (ROOT / (tag + "-gate.txt")).read_text(encoding="utf-8-sig")
        for d in dirs:
            assert read(ROOT / d, "prompt_ids") == read(ref, "prompt_ids")
            assert read(ROOT / d, "generated_ids") == read(ref, "generated_ids")
            assert (ROOT / d / "out.txt").read_bytes() == (ref / "out.txt").read_bytes()
        rows = [r for d in dirs for r in trace(d)]
        assert len(rows) == 12 and sum(r["visible"] for r in rows) == 4262
        cold = [r for r in rows if r["first"]]
        warm = [r for r in rows if not r["first"]]
        assert len(cold) == 2 and len(warm) == 10
        assert (ROOT / url).exists()
        data.append(dict(tag=tag, name=description, url=url, pooled=pooled(rows),
                         first=pooled(cold), warm=pooled(warm), low=min(r["rate"] for r in rows),
                         prefill=mean(r["pre"] for r in cold)/1000,
                         ttft=mean(r["ttft"] for r in cold)/1000,
                         p50_us=median(r["p50"] for r in rows)*1000,
                         gap=median(r["p95"] for r in rows)))
    assert abs(data[0]["pooled"]-BASE)<.001
    return data


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Qwen4 · 150K benchmark history</title>
<style>
*{box-sizing:border-box}body{background:#f4f5f0;color:#132c2a;font:16px/1.5 system-ui;margin:0}
main{width:min(1100px,95%);margin:3em auto}section{padding:clamp(15px,3vw,30px);background:#fff;border-radius:15px;margin:20px 0;border:1px solid #dce0db}
h1{font-size:clamp(28px,4vw,45px);margin:.1em 0;letter-spacing:-.04em;line-height:1.15}
h2{font-size:20px;margin:0 0 .4em}p{margin:.6em 0}header small{font-weight:700;letter-spacing:.09em}
a{color:#086552;font-weight:650;text-decoration-thickness:1px;text-underline-offset:3px}
select{font:inherit;border:1px solid #97a7a1;background:white;color:inherit;padding:6px 10px;border-radius:8px;max-width:100%}
.chartrow{display:grid;grid-template-columns:minmax(125px,32%) 1fr 67px;align-items:center;gap:12px;margin:22px 0;font-size:14px}
.rail{height:20px;background:#ebefed;border-radius:4px;position:relative}.bar{height:100%;background:#5d867e;border-radius:4px}
.chartrow:last-child .bar{background:#086552}.tick{position:absolute;top:-5px;height:30px;border-left:2px dashed #aa591d}
b,td{text-align:right;font-variant-numeric:tabular-nums}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap}
td,th{padding:12px 9px;border-bottom:1px solid #e1e6e1;font-size:14px;text-align:right}td:first-child,th:first-child{text-align:left}
tr:last-child td{background:#edf6f2;font-weight:bold}small,#note{color:#455f58}#note{font-size:14px}
#summary{font-size:18px}strong{color:#065c4a}
@media(max-width:580px){main{margin:20px auto}.chartrow{gap:6px;font-size:13px}section{border-radius:10px}}
</style>
<main><header><small>RTX 3090 &nbsp; / &nbsp; QWEN4–35B–A3B &nbsp; / &nbsp; UD-Q4_K_XL</small>
<h1>150,000 tokens in context</h1>
<p id="summary"></p></header>
<section><label for="metric"><strong>Compare</strong></label> &nbsp;<select id="metric"></select>
<p id="note"></p><div id="bars" aria-live="polite"></div>
<small>Each build includes two fresh requests and ten prefix hits. Select a build for the full results.</small></section>
<section><h2>Timing details</h2><div class="scroll"><table><thead><tr><th>Build</th><th>Pooled</th><th>First</th><th>Warm</th><th>Slowest</th><th>Prefill</th><th>TTFT</th><th>p50 gap</th><th>p95 gap</th></tr></thead><tbody></tbody></table></div>
<p>Rates use visible tokens per second between the first and last flushed tokens. First and warm columns pool the two fresh and ten cached responses separately. First-token latency includes prefill and excludes setup.</p>
<p>All builds matched the reference prompt, 4,262 visible token IDs and rendered bytes. They retain a 512-token output reserve. The frozen control uses ordinary decoding. The later builds verify DFlash2 proposals in groups. They can flush several tokens within microseconds of each other, followed by a longer pause. Gap columns show the median of each stream’s percentile.</p>
<small>This is a repeated coding fixture. The measurements do not establish a general-purpose rate or correctness on other tasks.</small></section></main>
<script>
const data=DATA_HERE, goal=GOAL_HERE;
const metrics=[
['pooled','All streams','tok/s',goal],['first','First answers','tok/s'],['warm','Warm answers','tok/s'],
['low','Slowest stream','tok/s',300],['prefill','Mean fresh prefill','s'],['ttft','Mean first token','s'],['p50_us','Median stream p50 gap','µs'],['gap','Median stream p95 gap','ms']];
const select=document.querySelector('select'),bars=document.querySelector('#bars');
const latest=data.at(-1),base=data[0],pct=100*(latest.pooled/base.pooled-1);
document.querySelector('#summary').innerHTML='<strong>'+latest.pooled.toFixed(2)+' tok/s</strong> in the latest build, '+pct.toFixed(2)+'% above the frozen control. Mean fresh prefill fell by '+(base.prefill-latest.prefill).toFixed(2)+' seconds.';
for(const [key,label] of metrics) select.add(new Option(label,key));
function fmt(v){return v.toFixed(2)}
function render(){
 const [key,label,unit,target]=metrics[select.selectedIndex], max=1.04*Math.max(target||0,...data.map(d=>d[key]));
 document.querySelector('#note').textContent=label+' in '+unit+'. '+(unit=='tok/s'?'Higher':'Lower')+' is better.'+(target?' The dashed line marks the '+target+' '+unit+' threshold.':'');
 const tick=target?'<div class="tick" style="left:'+100*target/max+'%"></div>':'';
 bars.innerHTML=data.map(d=>'<div class="chartrow"><a href="'+d.url+'">'+d.name+'</a><div class="rail"><div class="bar" style="width:'+100*d[key]/max+'%"></div>'+tick+'</div><b>'+fmt(d[key])+'</b></div>').join('');
}
document.querySelector('tbody').innerHTML=data.map(d=>'<tr><td><a href="'+d.url+'">'+d.tag+'</a></td>'+metrics.map(([k,l,u])=>'<td>'+fmt(d[k])+(u=='tok/s'?'':' '+u)+'</td>').join('')+'</tr>').join('');
select.onchange=render;render();
</script></html>"""


if __name__ == "__main__":
    runs = collect(len(COLLECTION))
    print(json.dumps(runs, indent=2))
    (ROOT / "progress150.html").write_text(
        PAGE.replace("DATA_HERE", json.dumps(runs)).replace("GOAL_HERE", str(GOAL)), encoding="utf-8")
