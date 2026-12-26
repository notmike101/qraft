"""Render an offline, auditable report from the qualified CLI runs."""
from pathlib import Path
from compare150 import summary, read
import csv
import json
import re

root=Path("results")
names=["v4-slim-fresh","v4-slim-repeat","v4-double-control","v4-double-split","v4-double-repeat"]
titles=["Frozen A","Frozen B","Control recheck","Split A","Split B"]
records=[summary(root,n) for n in names]
def pooled(series):
    return 1000*sum(len(x)-1 for x in series)/sum(x[-1]-x[0] for x in series)
def streams(name):
    values=[list(map(float,line.split()[1:])) for line in read(root/name,'visible_ms')]
    assert len(values)==6 and all(all(b>a for a,b in zip(v,v[1:])) for v in values)
    return values
data=[streams(n) for n in names]
frozen=pooled(data[0]+data[1])
assert abs(frozen-152.67543035611448)<1e-9
actual=pooled(data[3]+data[4])
slowest=min(pooled([q]) for q in data[3]+data[4])
target=305.351
status="Met" if actual>=target and slowest>=300 else "Open"
def meta(n): return json.loads((root/n/'identity.json').read_text())
assert len({meta(n)['pid'] for n in names[3:]})==2
assert len({meta(n)['sha256'] for n in names[3:]})==1
page="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>Qwen4 | 150K doubling trial</title>
<style>
*{box-sizing:border-box}body{font:16px/1.5 system-ui;background:#10191f;color:#f7f7ee;margin:0 auto;max-width:1040px;padding:4vw 24px 72px;font-variant-numeric:tabular-nums}
h1{font-size:clamp(28px,5vw,50px);line-height:1.12;margin:10px 0}h2{margin:34px 0 8px;font-size:21px}p,small{color:#bbcacd}small{letter-spacing:1.5px;text-transform:uppercase}
a{color:#89e7d8}section{background:#1a2931;border-radius:14px;padding:18px 20px;margin-top:16px;overflow:auto}
strong{font-size:31px;display:block}table{font-size:14px;border-collapse:collapse;width:100%;white-space:nowrap}
td,th{padding:8px 12px;border-bottom:1px solid #41525c;text-align:right}td:first-child,th:first-child{text-align:left;padding-left:0}
td:last-child,th:last-child{padding-right:0}td{color:#d1dde0}tr:last-child td{border-bottom:none}
.row{display:flex;gap:18px;flex-wrap:wrap}.row section{flex:1;min-width:170px}
.bar{display:inline-block;height:11px;border-radius:2px;background:#65cfbf}.line{width:100%;background:#30414a;border-radius:3px;height:11px;display:flex}
i{color:#fbd485;font-style:normal}summary{cursor:pointer;padding:10px 0}details{margin-top:6px;border-top:1px solid #445860}
</style>
<small>Standalone CUDA · RTX 3090 · UD-Q4_K_XL</small>
<h1>150K coding throughput</h1>
<p>150,000 occupied tokens and 512 reserved positions. One stream at a time. Temperature 1, top-k 20, top-p 0.95. Each process evaluates the whole prompt, then reuses its exact prefix for five more answers.</p>
"""
page+=f"""<div class=row><section>Frozen pool<strong>{frozen:.3f}</strong>visible tok/s</section>
<section>Split pool<strong>{actual:.3f}</strong>{100*(actual/frozen-1):+.2f}% over frozen</section>
<section>Goal · <i>{status}</i><strong>{target:.3f}</strong>minimum 300 per answer</section></div>
<h2>Visible generation</h2><p>Each bar uses the same 305.351 tok/s scale. Rates pool first-to-last visible intervals, excluding the first token. Each cell below covers six answers. Slowest split answer reached {slowest:.3f} tok/s.</p><section>"""
for title,series in zip(titles,data):
    value=pooled(series)
    page+=f'<div style="margin:8px 0 16px">{title} &nbsp; {value:.3f} tok/s<div class=line><span class=bar style="width:{min(100,value*100/target):.4f}%"></span></div></div>'
page+="""</section><h2>Fresh prompt and prefix reuse</h2><section><table>
<tr><th>Run</th><th>Load s</th><th>Prefill s</th><th>Prompt tok/s</th><th>TTFT s</th><th>First tok/s</th><th>Warm pool</th></tr>"""
for n,title,row,series in zip(names,titles,records,data):
    load=float(re.search(r'load_ms=([0-9.]+)',(root/n/'log.txt').read_text())[1])/1000
    page+=f"""<tr><td><a href="{n}/timings.csv">{title}</a></td><td>{load:.3f}</td><td>{row['fresh_s']:.3f}</td>
<td>{row['prompt_tps']}</td><td>{row['ttft_s']:.3f}</td><td>{row['first_tps']:.3f}</td><td>{pooled(series[1:]):.3f}</td></tr>"""
page+="""</table></section><p>Load is separate. Time to first token starts with the request. The first and warm columns show generation rates after TTFT.</p>
<h2>Per-answer evidence</h2><p>Open a run to see response lengths, generation, token gaps, end-to-end speed and logical expert plus KV transfer demand. Every output matches the original target trace. Seed 17 retains a failing assertion. Seeds 17, 19 and 20 retain the original fractional-interval failures.</p><section>"""
for n,title in zip(names,titles):
    page+=f"""<details><summary>{title}</summary><table><tr><th>Seed</th><th>Visible</th><th>Tok/s</th><th>P50 ms</th><th>P95 ms</th><th>End-to-end tok/s</th><th>MB/step</th></tr>"""
    with (root/n/'timings.csv').open() as f:
        for r in csv.DictReader(f):
            page+='<tr>'+''.join(f'<td>{float(r[k]):.3f}</td>' if k in ('p50','p95') else '<td>'+r[k]+'</td>' for k in ['seed','visible','gen_tps','p50','p95','e2e_tps','combined_MB_per_token'])+'</tr>'
    page+=f'</table><p><a href="{n}/identity.json">Identity</a> · <a href="{n}/out.txt">Rendered output</a> · <a href="{n}/kv.log">Memory</a> · <a href="{n}/answers.log">Quality checks</a></p></details>'
page+='''</section><h2>Diagnostic evidence</h2><p>Only unprofiled CLI output counts toward the goal. The following measurements isolate engineering costs.</p>
<a href="v5-verify.txt">Target verification</a> · <a href="v5-blockroof.csv">Acceptance model</a> · <a href="../profiles/v5-control-cost.txt">Nsight Systems</a> · <a href="../profiles/v5-split-stat.txt">Nsight Compute</a> · <a href="../DOUBLE150.md">Engineering notes</a></html>'''
for href in re.findall(r'href="([^"]+)"',page):
    assert (root/href).is_file(),href
(root/'double150.html').write_text(page,encoding="utf-8")
print("Verified 30 streams and local evidence links",frozen,actual,status)
