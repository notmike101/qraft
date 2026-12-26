"""Build a self-contained reply pacing report using the public interval table."""
import argparse
from pathlib import Path
from statistics import median

import pacing47
from pacing47 import SPAN, read, report, windows


def panel(label, gaps):
    rates = list(windows(gaps))
    total = len(gaps)
    left, width = 55, 867
    # One fixed vertical scale per metric, so changing replies is comparable.
    def x(index):
        return left + index * width / total
    def y(rate):
        return 246 - rate * .4
    def line(x1, y1, x2, y2, color, dashed=""):
        return (f'<path d="M{x1:.1f} {y1:.1f} L{x2:.1f} {y2:.1f}" '
                f'stroke="{color}" stroke-dasharray="{dashed or "none"}" />')
    def text(x, y, value, anchor="end"):
        return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}">{value}</text>'
    chart = []
    assert max(rates) < 550 and max(gaps) < 600000
    for tick in range(0, 501, 100):
        chart.append(line(left, y(tick), left+width, y(tick),
                          "#bd551f" if tick == 300 else "#dce6e9", "5 3" if tick == 300 else ""))
        chart.append(text(left-9, y(tick)+4, tick))
    for tick in (0, 20, 40, 60):
        height = 408 - tick*1.7
        chart.append(line(left, height, left+width, height, "#dce6e9"))
        chart.append(text(left-9, height+4, tick))
    for index in range(6):
        pos = round(index*total/5)
        chart.append(text(x(pos), 434, pos+1, "middle"))
    chart.append(text(left, 18, "Visible tokens/s over the previous 64 intervals", "start"))
    chart.append(text(left, 287, "Time since previous token (ms)", "start"))
    chart.append(text(left+width/2, 460, "Token in reply", "middle"))
    points = " ".join(f"{x(i):.2f},{y(rate):.2f}" for i, rate in enumerate(rates, SPAN))
    chart.append(f'<polyline points="{points}" fill="none" stroke="#006c70" stroke-width="2" />')
    for slow in (False, True):
        bars = " ".join(f"M{x(i):.2f} 408v{-g/10000*1.7:.2f}" for i, g in enumerate(gaps, 1)
                        if (g > 200000) == slow)
        if bars:
            color = "#bf5016" if slow else "#47708a"
            chart.append(f'<path d="{bars}" stroke="{color}" stroke-width="1.1" />')
    whole = 1e7*total/sum(gaps)
    return f"""<section hidden>
    <h2>{label}</h2>
    <div class="numbers">
    <div>Whole reply<strong>{whole:.2f} tok/s</strong></div>
    <div>Slowest window<strong>{min(rates):.2f} tok/s</strong></div>
    <div>Median window<strong>{median(rates):.2f} tok/s</strong></div>
    <div>Longest gap<strong>{max(gaps)/10000:.2f} ms</strong></div>
    </div>
    <div class="scroll"><svg role="img" aria-label="Rolling rate and gaps for {total+1} tokens"
        viewBox="0 0 952 478">{''.join(chart)}</svg></div>
    </section>"""


def generate(v48=False, v49=False, v50=False, v51=False, v52=False, v53=False, v54=False, v55=False, v56=False, v57=False):
    if v57:
        from check57 import AGENT, BASE, LIVE, B
        previous, current = "v56", "v57"
        data = read(B / "v56-pacing.csv") + read(B / "v57-pacing.csv")
    elif v56:
        from check56 import AGENT, BASE, LIVE, B
        previous, current = "v55", "v56"
        data = read(B / "v55-pacing.csv") + read(B / "v56-pacing.csv")
    elif v55:
        from check55 import AGENT, BASE, LIVE, B
        previous, current = "v54", "v55"
        data = read(B / "v54-pacing.csv") + read(B / "v55-pacing.csv")
    elif v54:
        from check54 import AGENT, BASE, LIVE, B
        previous, current = "v53", "v54"
        data = read(B / "v53-pacing.csv") + read(B / "v54-pacing.csv")
    elif v53:
        from check53 import AGENT, BASE, LIVE, B
        previous, current = "v52", "v53"
        data = read(B / "v52-pacing.csv") + read(B / "v53-pacing.csv")
    elif v52:
        from check52 import AGENT, BASE, LIVE, B
        previous, current = "v51", "v52"
        data = read(B / "v51-pacing.csv") + read(B / "v52-pacing.csv")
    elif v51:
        from check51 import AGENT, BASE, LIVE, B
        previous, current = "v50", "v51"
        data = read(B / "v50-pacing.csv") + read(B / "v51-pacing.csv")
    elif v50:
        from check50 import AGENT, BASE, LIVE, B
        previous, current = "v49", "v50"
        data = read(B / "v49-pacing.csv") + read(B / "v50-pacing.csv")
    elif v49:
        from pacing49 import AGENT, BASE, LIVE, combined
        previous, current = "v48", "v49"
        data = combined()
    elif v48:
        from pacing48 import AGENT, BASE, LIVE, combined
        previous, current = "v47", "v48"
        data = combined()
    else:
        from pacing47 import AGENT, BASE, LIVE
        previous, current = "v46", "v47"
        data = read(pacing47.FILE)
    report(data, previous, current, BASE, LIVE, AGENT)
    panels, names = [], []
    for case, a, b in (("150K start A", BASE[0], LIVE[0]), ("150K start B", BASE[1], LIVE[1]),
                       ("Coding investigation", *AGENT)):
        for reply in range(4 if a in AGENT else 6):
            title = f"Turn {reply+1}" if a in AGENT else f"Seed {reply+16}"
            names.append(f"{case} · {title}")
            for version, key in ((current, b), (previous, a)):
                sample, = [r for r in data if r["label"] == key and int(r["reply"]) == reply]
                gaps = list(map(int, sample["gaps_100ns"].split()))
                panels.append(panel(f"{version} · {len(gaps)+1} tokens", gaps))
    controls = "".join(f"<option>{v}</option>" for v in names)
    output = Path(f"results/{current}-pacing.html")
    output.parent.mkdir(exist_ok=True)
    experiment = "changing residual gate tiles" if v48 else "batching the PLE projections"
    if v49:
        experiment = "repricing verification batches"
    if v50:
        experiment = "queuing target replay and scoring candidates with SIMD"
    if v51:
        experiment = "writing DeltaNet projections directly into the rollback buffer"
    if v52:
        experiment = "preparing CUDA graphs during expert placement"
    if v53:
        experiment = "specializing short gates and vectorizing wide gate loads"
    if v54:
        experiment = "redistributing the prompt KV cache across layers"
    if v55:
        experiment = "increasing the source-ranked draft table to 26,624 rows"
    if v56:
        experiment = "changing the price of checking additional draft positions"
    if v57:
        experiment = "packing activations in the mixer and output kernels and parallelizing the attention maximum"
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Warpwren · Token pacing</title>
<style>
body{margin:0;color:#153442;background:#f2f6f6;font:16px/1.5 system-ui}
main{max-width:980px;padding:26px 16px;margin:auto}h1,h2,p{margin:4px 0 12px}
h1{font-size:clamp(26px,4vw,40px);letter-spacing:-.03em}h2{font-size:19px}
p{max-width:80ch}small{color:#006c70;font-weight:700;letter-spacing:.08em}
select{font:inherit;padding:8px;max-width:100%;border:1px solid #8aabb0;border-radius:6px}
section{background:white;margin:18px 0;padding:18px;border:1px solid #cddddd;border-radius:10px}
.numbers{display:grid;grid-template-columns:repeat(auto-fit,minmax(176px,1fr));font-size:14px;gap:10px}
strong{display:block;color:#006c70;font-size:21px;font-variant-numeric:tabular-nums}
.scroll{overflow-x:auto}svg{width:100%;min-width:680px;margin-top:14px}text{fill:#385461;font:14px system-ui}
</style><main><small>WARPWREN · RTX 3090</small><h1>How tokens arrive during a reply</h1>
<p>Compare the same reply before and after """ + experiment + """. Rates exclude the first-token wait.
The dashed line marks 300 tok/s. Orange bars mark gaps longer than 20 ms.</p>
<label>Reply <select id="reply">""" + controls + """</select></label>
<p>Each point covers 64 intervals ending at the indicated token. The first point appears at token 65.
Overlapping windows describe pacing within one reply. The speed target applies to whole replies.</p>
""" + "".join(panels) + """</main><script>
const chooser=document.getElementById("reply");
const panels=document.querySelectorAll("section");
function show(){panels.forEach((panel,i)=>{panel.hidden=Math.floor(i/2)!==chooser.selectedIndex})}
chooser.addEventListener("change",show);
show();
</script></html>"""
    output.write_text(page, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument("--v48", action="store_true", help="Compare v47 and v48")
    versions.add_argument("--v49", action="store_true", help="Compare v48 and v49")
    versions.add_argument("--v50", action="store_true", help="Compare v49 and v50")
    versions.add_argument("--v51", action="store_true", help="Compare v50 and v51")
    versions.add_argument("--v52", action="store_true", help="Compare v51 and v52")
    versions.add_argument("--v53", action="store_true", help="Compare v52 and v53")
    versions.add_argument("--v54", action="store_true", help="Compare v53 and v54")
    versions.add_argument("--v55", action="store_true", help="Compare v54 and v55")
    versions.add_argument("--v56", action="store_true", help="Compare v55 and v56")
    versions.add_argument("--v57", action="store_true", help="Compare v56 and v57")
    generate(**vars(parser.parse_args()))
