"""Compare validated CLI traces. All rates refer to actual flushed outputs."""
from pathlib import Path
import csv
from html import escape
import json
import re
from statistics import median, quantiles
import sys

from compare150 import read, summary
from host_chart import charts

P=Path('results')
BASE=152.67543035611448
GOAL=305.351

def trace(name):
    folder=P/name
    with (folder/'timings.csv').open() as f:
        rows=list(csv.DictReader(f))
    log=(folder/'log.txt').read_text()
    pre=float(re.search(r'prefill_ms=([0-9.]+)',log)[1])
    for i,(r,line) in enumerate(zip(rows,read(folder,'visible_ms'),strict=True)):
        stamps=list(map(float,line.split()[1:]))
        gaps=[b-a for a,b in zip(stamps,stamps[1:])]
        assert len(stamps)==int(r['visible']) and min(gaps)>=0
        duration=stamps[-1]-stamps[0]
        assert abs(1000*len(gaps)/duration-float(r['gen_tps']))<.01
        yield dict(run=name,seed=int(r['seed']),first=i==0,
                   visible=len(stamps),ms=duration,ttft=stamps[0],
                   rate=1000*len(gaps)/duration,pre=pre if i==0 else 0,
                   payload=(int(r['link_bytes'])+int(r['kv_link_bytes']))/1e6,
                   p50=median(gaps),p95=quantiles(gaps,n=20,method='inclusive')[18],
                   end=len(stamps)*1000/stamps[-1])

def pooled(rows):
    return 1000*sum(r['visible']-1 for r in rows)/sum(r['ms'] for r in rows)

def bar(title,value,color):
    return f'<div class="bar"><span>{title}</span><div class="track"><div style="width:{min(100,100*value/GOAL):.3f}%;background:{color}"></div></div><b>{value:.2f}</b></div>'

def build(label):
    names=[f'v4-{label}-{letter}' for letter in 'ab']
    gate=P/(label+'-gate.txt')
    assert gate.exists() and 'streams >=300' in gate.read_text(encoding='utf-8-sig')
    baseline=['v4-slim-fresh','v4-slim-repeat']
    for name in baseline:
        summary(P,name)
    control=[r for name in baseline for r in trace(name)]
    assert abs(pooled(control)-BASE)<.001
    hashes=set()
    for name in names:
        folder=P/name
        meta=json.loads((folder/'identity.json').read_text())
        assert meta['code']==0 and '--fresh' in meta['args'] and '--profile' not in meta['args']
        hashes.add((meta['sha256'],tuple(meta['args'][1:])))
        for key in ('prompt_ids','generated_ids'):
            assert read(folder,key)==read(P/baseline[0],key)
        assert (folder/'out.txt').read_bytes()==(P/baseline[0]/'out.txt').read_bytes()
    assert len(hashes)==1
    trials=[r for name in names for r in trace(name)]
    assert len(trials)==12 and sum(r['visible'] for r in trials)==4262
    rate=pooled(trials)
    floor=sum(r['rate']>=300 for r in trials)
    gain=100*(rate/BASE-1)
    cold=[r for r in trials if r['first']]
    warm=[r for r in trials if not r['first']]
    def table(rows):
        cells=''
        for row in rows:
            cells+='<tr class="'+('cold' if row['first'] else 'warm')+'">'
            cells+=f"""<td><a href="{escape(row['run'])}/timings.csv">{escape(row['run'])}</a></td>
                <td>{row['seed']}</td><td>{'Fresh' if row['first'] else 'Hit'}</td>
                <td>{row['visible']}</td><td>{row['ttft']/1000:.4f}</td>
                <td>{row['rate']:.2f}</td><td>{row['end']:.2f}</td>
                <td>{row['p50']*1000:.2f}</td><td>{row['p95']:.2f}</td><td>{row['payload']/(row['visible']-1):.3f}</td></tr>"""
        return """<div class="scroll"><table><thead><tr><th>Process</th><th>Seed</th><th>Prefix</th><th>Tokens</th>
                <th>TTFT s</th><th>Visible tok/s</th><th>Request tok/s</th>
                <th>p50 gap µs</th><th>p95 gap ms</th><th>MB / interval</th></tr></thead><tbody>"""+cells+'</tbody></table></div>'
    def mean_pre(rows):
        return sum(r['pre'] for r in rows)/2000
    style="""
    :root{font:16px/1.55 system-ui;color:#152a3b;background:#f3f6f8}
    main{max-width:1040px;margin:auto;padding:30px 16px}
    section{background:white;padding:22px 26px;border:1px solid #d9e1e5;border-radius:12px;margin:20px 0}
    h1,h2,p{margin:0 0 10px}h1{font-size:clamp(28px,4vw,42px);letter-spacing:-1px}
    h2{font-size:20px}a{color:#0e665d}strong{color:#065c52}
    .tag{color:#6e4a20;letter-spacing:1.4px;font-size:13px;font-weight:700}
    .bar{display:grid;grid-template-columns:125px 1fr 62px;gap:8px;align-items:center;margin:12px 0;font-variant-numeric:tabular-nums}
    .track{background:#edf0f3}.track div{height:14px}.bar b{text-align:right}
    .scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
    td,th{font-size:14px;white-space:nowrap;border-bottom:1px solid #dce4e9;padding:8px;text-align:right}
    td:first-child,th:first-child{text-align:left}.cold{background:#edf8f6}
    details summary{cursor:pointer;margin-bottom:8px}small{color:#536270}
    """
    methods = {'v57': 'docs/PACKED_ACTIVATIONS.md', 'v56': 'docs/BATCH_COSTS.md', 'v55': 'docs/DRAFT_COVERAGE.md', 'v54': 'docs/PAGE_BUDGET.md', 'v53': 'docs/SHORT_GATES.md', 'v52': 'docs/GRAPH_SETUP.md', 'v51': 'docs/DIRECT_JOURNAL.md', 'v50': 'docs/QUEUED_REPLAY.md', 'v49': 'docs/VERIFY_COSTS.md', 'v48': 'docs/MIX_ROWS.md', 'v47': 'docs/PLE_ROWS.md', 'v46': 'docs/STATE_BANKS.md', 'v45': 'docs/SOURCE_RANKS.md', 'v44': 'docs/COLD_GATES.md',
               'v43': 'docs/EXPERT_PANELS.md', 'v42': 'docs/INDEX_PANEL.md',
               'v41': 'docs/Q8_ROWS.md', 'v40': 'docs/TILED_HEAD.md', 'v39': 'docs/SHIFT_GATE.md', 'v38': 'docs/THREE_POSITIONS.md', 'v37': 'docs/TILED_NORM.md', 'v33': 'docs/REDUCTIONS.md', 'v32': 'WINDOW150.md', 'v30': 'SIX150.md', 'v29': 'TILES150.md', 'v28': 'BIAS150.md', 'v27': 'LANES150.md', 'v26': 'HEAD150.md', 'v25': 'ROWS150.md', 'v23': 'SHARED150.md', 'v22': 'PAGES150.md', 'v21': 'SCALAR150.md', 'v20': 'JOINT150.md', 'v19': 'GATE150.md', 'v18': 'WIDTH150.md', 'v17': 'TRANSFER150.md', 'v16': 'GROUP150.md', 'v14': 'BATCH150.md', 'v13': 'EXPERT150.md', 'v12': 'DENSE150.md', 'v11': 'MATRIX150.md', 'v10': 'ATTENTION150.md', 'v9': 'ROUTING150.md', 'v8': 'PROMPT150.md',
               'v7': 'FUSED150.md'}.get(label.split('-')[0], 'DRAFT150.md')
    page=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
    <title>Qwen4 150K / live generation</title><style>{style}</style><main>
    <div class="tag">RTX 3090 &nbsp; / &nbsp; 150,000 INPUT + 512 RESERVED &nbsp; / &nbsp; ONE USER</div>
    <h1>Live generation at {rate:.2f} tok/s</h1>
    <p>Qwen4-35B-A3B UD-Q4_K_XL with an optional BF16 DFlash2 draft. The custom CUDA engine sampled the full target vocabulary.</p>
    <section><h2>{gain:+.2f}% over v4-slim</h2>
    {bar('Frozen control',BASE,'#708399')}
    {bar('Adaptive draft',rate,'#057766')}
    {bar('Goal',GOAL,'#b96f28')}
    <p>First answers pooled at <strong>{pooled(cold):.2f} tok/s</strong>. Ten exact-prefix hits pooled at <strong>{pooled(warm):.2f} tok/s</strong>.
    {floor} of 12 streams reached 300 tok/s. The pooled requirement is 305.351 tok/s.</p>
    <small>First-to-last time includes gaps between verified groups. The 4,250 intervals exclude each first token. All 4,262 IDs, rendered bytes and EOS stops matched the control.</small></section>
    <section><h2>Fresh start and delivery latency</h2>
    <p>Prefill took {cold[0]['pre']/1000:.2f} and {cold[1]['pre']/1000:.2f} seconds. The mean changed from {mean_pre(control):.2f} to {mean_pre(cold):.2f} seconds.
    The first token arrived after {cold[0]['ttft']/1000:.2f} and {cold[1]['ttft']/1000:.2f} seconds from request start. Model loading is separate.</p>
    <p>Median per-stream p95 token gap changed from {median(r['p95'] for r in control):.2f} to {median(r['p95'] for r in trials):.2f} ms. Several verified tokens can appear together.</p>
    {table(trials)}<details><summary>Show frozen control</summary>{table(control)}</details>
    <small>Request rate includes time to first token. Payload includes demand reads of expert weights and KV pages only. Click a process for the source CSV.</small></section>
    {charts([P/name for name in names])}
    <p><a href="{gate.name}">Two-process validation and memory readings</a> · <a href="../{methods}">Methods and limitations</a></p>
    </main></html>"""
    (P/(label+'.html')).write_text(page,encoding='utf-8')
    print(rate,gain,mean_pre(control),mean_pre(cold),median(r['p95'] for r in control),median(r['p95'] for r in trials))

if __name__=='__main__':
    build(sys.argv[1])
