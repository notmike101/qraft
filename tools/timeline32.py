"""Show where the twelve 150K replies spent their streaming time."""
import json
from html import escape
from pathlib import Path
from gains30 import P, changes, measure, BASE, GOAL
from compare32 import live


def render():
    if not __debug__:
        raise RuntimeError("enable assertions")
    data={int(k):v for k,v in json.loads((P/"v30-breakdown.json").read_text()).items()}
    assert data.keys()==changes.keys() and abs(data[4]["speed"]-BASE)<1e-6
    data[32]=measure(live,P/"v4-slim-fresh")
    notes={**changes,32:("WINDOW","Distribute expert reductions across lanes. Use TF32 Tensor Core operations for draft attention.")}
    control=data[4]["seconds"]
    budget=4250/GOAL
    page=[f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Where the 11.49 seconds went · Qwen4</title>
<style>
*{{box-sizing:border-box}}body{{font:16px/1.5 system-ui,sans-serif;color:#192e34;background:#f6f5ef;margin:0}}
main{{margin:auto;padding:3vw;max-width:1050px}}h1{{max-width:22ch;font-size:clamp(32px,5vw,53px);line-height:1.05;letter-spacing:-.045em}}
a{{color:#006762}}header p,footer p{{max-width:74ch}}small{{font-weight:600;letter-spacing:.09em}}
section{{margin:28px 0;background:white;border-radius:16px;padding:2% 3%;font-variant-numeric:tabular-nums}}
details{{border-top:1px solid #d8dedb;padding:10px 0}}summary{{display:grid;grid-template-columns:4em 1fr 4.6em 4.6em;align-items:center;gap:.5em;cursor:pointer}}
summary:hover,summary:focus-visible{{background:#eff9f3}}summary strong::before{{content:"＋ ";color:#146661}}details[open] strong::before{{content:"− "}}
summary span,summary b{{text-align:right}}details p{{margin:.55em 0 .7em;max-width:78ch}}
.track{{position:relative;display:flex;background:#eef0ed;height:20px}}.track::after{{content:"";position:absolute;top:-4px;bottom:-4px;left:{budget/control*100:.3f}%;border-left:1.5px dashed #061012}}
.base{{background:#526775}}.verify{{background:#08756e}}.draft{{background:#efa046}}.rest{{background:#9eaabc}}
i{{display:inline-block;width:13px;height:13px;margin-right:5px}}nav{{display:flex;gap:16px;flex-wrap:wrap;margin:14px 0}}
@media(max-width:540px){{summary{{font-size:13px;grid-template-columns:3.8em 1fr 3.6em 3.8em}}section{{padding:2%}}}}
</style><main><header><small>QWEN4 · 150,000 INPUT TOKENS · RTX 3090</small>
<h1>Where the 11.49 seconds went</h1>
<p>The same 12 answers streamed in {control:.2f} seconds on v4 and {data[30]['seconds']:.2f} on v30.
That’s {100*(data[30]['speed']/BASE-1):.2f}% more tokens per second. The latest experiment, v32, took {data[32]['seconds']:.2f} seconds.</p>
<p>Open a row to see the change and the cost of starting from scratch. Shorter bars are faster.
The dashed line marks the {budget:.2f} seconds available at {GOAL:.3f} tok/s.</p></header>
<section><nav><span><i class="base"></i>Scalar generation</span><span><i class="verify"></i>Target verification</span>
<span><i class="draft"></i>Draft</span><span><i class="rest"></i>Remaining time</span></nav>
<div style="display:grid;grid-template-columns:4em 1fr 4.6em 4.6em;text-align:right;gap:.5em;padding-bottom:8px"><b>Build</b><span>Streaming time</span><b>sec</b><b>tok/s</b></div>"""]
    prior=4
    for stage,r in data.items():
        doc,note=notes[stage]
        total=r["seconds"]
        detail=""
        if stage<6:
            parts=[("base",total)]
        else:
            verify,draft=r["verify_ms"]/1000,r["draft_ms"]/1000
            parts=[("verify",verify),("draft",draft),("rest",total-verify-draft)]
            detail=(f"Target verification took {verify:.2f} s and drafting took {draft:.2f} s. "
                    f"The target accepted {r['accepted']:,} of {r['proposals']:,} proposals across {r['rounds']:,} rounds.")
        assert all(0<t<=control for _,t in parts)
        bar="".join(f'<span class="{name}" style="width:{100*t/control:.4f}%"></span>' for name,t in parts)
        diff=f"{r['speed']-data[prior]['speed']:+.2f} tok/s vs v{prior}." if stage!=4 else "Frozen control."
        state=" open" if stage in (4,30,32) else ""
        page.append(f"""<details{state}><summary><strong>v{stage}</strong><div class="track">{bar}</div>
<span>{total:.2f}</span><b>{r['speed']:.2f}</b></summary><p>{escape(note)} <a href="../{doc}150.md">{diff}</a></p>
<p>{detail} Fresh prefill averaged {r['prefill']:.2f} s. The first token arrived after {r['ttft']:.2f} s on average.
The slowest reply streamed at {r['lowest']:.2f} tok/s.</p></details>""")
        if stage!=26:
            prior=stage
    page.append("""</section><footer><p>Two independent starts per build, each with one fresh prompt and five warm streams.
All 4,262 token IDs and the rendered bytes agree. The bars pool 4,250 first-to-last intervals. Phase times are estimates from per-round measurements.
Differences include all changes between builds and timing variation. The v26 experiment was reverted, so v27 compares with v25.</p>
<p><a href="progress150.html">Compare prefill and token delays</a> · <a href="agent30-workday.html">Read the agent conversations</a></p></footer></main></html>""")
    (P/"timeline150.html").write_text("\n".join(page),encoding="utf-8")
    print(len(notes),"builds checked",data[32])


if __name__=="__main__": render()
