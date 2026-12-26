"""Build a self-contained, script-free report from verified cold CLI runs."""
import csv
import html
import json
from pathlib import Path
import statistics as stats
import sys
from compare150 import summary, read

root = Path("results")


def intervals(times):
    values = [float(t) for t in times.split()[1:]]
    return [b-a for a, b in zip(values, values[1:])]


def chart(gaps, seed):
    # Every point includes all intervals from the first output through that token.
    total = 0.
    speeds = []
    for i, ms in enumerate(gaps, 1):
        total += ms
        speeds.append(i * 1000 / total)
    lo, hi = min(148, int(min(speeds))-1), max(152, int(max(speeds))+1)
    y = lambda v: 25 + 132*(hi-v)/(hi-lo)
    points = " ".join(f"{62+800*i/(len(gaps)-1):.2f},{y(v):.2f}" for i,v in enumerate(speeds))
    return f"""<svg role="img" aria-label="Cumulative generation speed for seed {seed}" viewBox="0 0 908 194">
    <path d="M62 25V157H862" fill="none" stroke="#94a6ae"/>
    <line x1="62" x2="862" y1="{y(150)}" y2="{y(150)}" stroke="#b15310" stroke-dasharray="6 4"/>
    <polyline stroke="#006d68" fill="none" stroke-width="2" points="{points}"/>
    <g font-size="13" fill="#47606d"><text x="18" y="30">{hi}</text><text x="18" y="160">{lo}</text>
    <text x="869" y="{y(150)+4}" fill="#98400c">150</text>
    <text x="62" y="180">2</text><text x="450" y="180" text-anchor="middle">Visible tokens emitted</text>
    <text x="862" y="180" text-anchor="end">{len(gaps)+1}</text></g></svg>"""


def cell(name, index):
    data = summary(root, name)
    folder = root / name
    with (folder/"timings.csv").open() as f:
        rows = list(csv.DictReader(f))
    meta = json.loads((folder/"identity.json").read_text())
    lines = read(folder,"visible_ms")
    assert len(lines) == 6
    samples = []
    for row, line in zip(rows, lines):
        g = intervals(line)
        speed = 1000*len(g)/sum(g)
        seed = int(row["seed"])
        label = 'Fresh' if not samples else 'Warm'
        samples.append(f"""<details><summary>
          <span>{label} · {seed}</span><strong class="{'ok' if speed>=150 else 'miss'}">{speed:.3f} tok/s</strong>
          <span>{len(g)+1} tokens</span><span>p95 {float(row['p95']):.3f} ms</span>
          <span>{float(row['combined_MB_per_token']):.3f} MB/step</span></summary>
          <p>Speed since first visible token in tok/s. Dashed line marks 150.
          Median gap {stats.median(g):.3f} ms. Request-wide speed {float(row['e2e_tps']):.3f} tok/s.</p>
          {chart(g,seed)}</details>""")
    return f"""<section><h2>Cold start {index} <small>{data['above_floor']} of 6 streams at or above 150 tok/s</small></h2>
        <p>Fresh prefill <b>{data['fresh_s']} s</b> · {data['prompt_tps']} prompt tok/s · First visible token {data['ttft_s']} s after request
        · Warm pooled {data['warm_pooled']} tok/s</p>{''.join(samples)}
        <p><a href="{html.escape(name)}/timings.csv">Timing data</a> ·
        <a href="{html.escape(name)}/kv.log">Transfer audit</a> ·
        <a href="{html.escape(name)}/gate.log">Acceptance check</a> ·
        <a href="{html.escape(name)}/answers.log">Code behavior</a></p>
        <small>Executable SHA256 {meta['sha256']}</small></section>"""


def main(names):
    assert names
    sections = "".join(cell(name, i+1) for i, name in enumerate(names))
    page = """<!DOCTYPE html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen4 on RTX 3090 | 150K measurements</title>
<style>
*{box-sizing:border-box}body{max-width:1000px;margin:auto;padding:4% 3%;background:#f4f7f8;color:#142f3e;font:16px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1{font-size:clamp(28px,4vw,41px);margin:.2em 0;letter-spacing:-.04em}h2{margin:0;font-size:23px}
small{font-size:13px;font-weight:500;color:#506571;overflow-wrap:anywhere}h2 small{display:block}
section{border:1px solid #cfdbdf;background:white;border-radius:14px;padding:2.7%;margin:24px 0}
details{border-top:1px solid #d2dcdf}summary{display:grid;align-items:center;grid-template-columns:1.1fr 1.35fr 1fr 1.15fr 1.3fr auto;gap:8px;cursor:pointer;padding:13px 0;font-size:15px}
summary:after{content:'+'}details[open] summary:after{content:'−'}summary:hover,details[open]{background:#eff7f7}
a,.ok{color:#006760}.miss{color:#98400c}svg{width:100%;display:block}p{font-size:15px}
@media(max-width:740px){summary{grid-template-columns:repeat(2,1fr)}}
</style><main><small>STANDALONE CUDA ENGINE &nbsp; / &nbsp; RTX 3090 &nbsp; / &nbsp; UD-Q4_K_XL</small>
<h1>Qwen4 generation at 150K tokens</h1>
<p>Each process prefills the same 150,000-token Python fixture and reserves 512 output positions. Seeds 16–21 restore the same prefix after the first stream. Output bytes, all 2,131 token IDs and EOS match the original control in every set.</p>
<p>Expand a row for the running average since the first visible token. The floor applies to each completed stream. MB/step counts host reads for experts and KV pages during decode. It excludes the 2.46 GB archive created after prefill. First-token times exclude model loading.</p>
""" + sections + """<p>The original control took 917.827 s for prefill and generated 28.587 tok/s on its first answer. The reference itself has a failing generated assertion at seed 17 and fractional-endpoint errors at seeds 17, 19 and 20. This benchmark tests one repeated coding fixture.</p>
<p><a href="v4-summary.csv">Earlier builds and controls</a> · <a href="../TUNING150.md">Reproduction notes</a></p></main></html>"""
    (root/"150k.html").write_text(page, encoding="utf-8")


if __name__=="__main__":
    main(sys.argv[1:])
