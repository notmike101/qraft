"""Audit the wide Q4 and draw-aware trials. Requires Python assertions."""
import json
from statistics import median
import sys

from compare18 import compare
from forecast59 import save
from opening58 import AGENT, B, FIXED, WIDTHS, process, read, request_rows, signatures
from trials58 import hardware

SHA = "683828769e215501a285994d15a793a13089a3a112fc873f0fec5efa8bef110a"
CASES = [
    ("agent59-cache-plan59", True, True),
    ("agent58-cache-base59", True, False),
    ("v59-base", False, False),
    ("v59-plan", False, True),
]


def verify(name, agent, active, *, binary=SHA, zip_q8=False):
    label = AGENT if agent else FIXED
    prior, ref = process(label)
    root, meta = process(name)
    assert meta["sha256"]==binary
    options = ["--shape-q8"] + (["--wide-q4","--draw-weight","0.5"] if active else [])
    if zip_q8:
        options.append("--zip-q8")
    assert signatures(root,"zip_q8=")==(["zip_q8=1"] if zip_q8 else [])
    args = meta["args"][1:]
    expected = ref["args"][1:]
    if agent:
        expected[expected.index("--agent-session")+1] = str(root)+"-inputs"
        old = read(prior/"turns.csv")
        turns = read(root/"turns.csv")
        assert int(turns[-1]["occupied"])==199194
        report = json.loads((root/"agent.json").read_bytes())
        assert report["input_tokens"]==192574 and report["source_files"]==74
        assert report["shape_q8"] and report["wide_q4"]==active
        assert report.get("zip_q8",False)==zip_q8
        assert report["draw_weight"]==(.5 if active else None)
        for a,b in zip(old,turns,strict=True):
            assert all(a[k]==b[k] for k in "turn task passed input added cached occupied visible eos".split())
    for flag in options:
        assert args.count(flag)==1
        args.remove(flag)
    assert args==expected
    assert signatures(root,"shape_q8=")==["shape_q8=1"]
    assert signatures(root,"wide_q4=")==(["wide_q4=1"] if active else [])
    assert signatures(root,"draw_weight=")==(["draw_weight=0.5"] if active else [])
    labels = [label,name]
    compare(labels,agent=agent,ignore=tuple(options),draft_rows=dict.fromkeys(labels,26624))
    stable = ("future_sweep ","draft_shadow=","sweep_space=","expert_cache ","cached=")
    if not active:
        stable += ("widths_123468 ","bank_steps=","kv_misses=")
    for key in stable:
        assert signatures(prior,key)==signatures(root,key),key
    return request_rows(name,root,meta,agent,True)


def export(cases=CASES, validator=verify, writer=save):
    rows, events, hosts, blocks, waits = [], [], [], [], []
    for name,agent,active in cases:
        group = validator(name,agent,active)
        root,_ = process(name)
        rows.extend(dict(wide_q4=int(active),draw_weight=.5 if active else 0,**r) for r in group)
        sweep, = signatures(root,"sweep_space=")
        traffic = dict(x.split("=") for x in sweep.split())
        hosts.extend(dict(**record,**traffic) for record in hardware(name,group[0]))
        if agent:
            for turn,(r,line) in enumerate(zip(group[1:],signatures(root,"known_rows="),strict=True),1):
                parts = dict(s.split("=") for s in line.split())
                assert 0<float(parts["known_ms"])<r["ttft_ms"]
                waits.append(dict(label=name,turn=turn,**parts,evaluated=r["evaluated"],
                                  ttft_ms=r["ttft_ms"],remaining_ms=round(r["ttft_ms"]-float(parts["known_ms"]),5)))
        for line in signatures(root,"width_cost "):
            events.append(dict(label=name,**dict(x.split("=") for x in line.split()[1:])))
        for line in signatures(root,"prefill pos="):
            blocks.append(dict(label=name,**dict(x.split("=") for x in line.split()[1:])))
    writer("trials",rows)
    writer("rounds",events)
    writer("hardware",hosts)
    writer("waits",waits)
    writer("chunks",blocks)


def summary(rows,events,agent,active):
    def total(k):
        return sum(int(x[k]) for x in rows)
    def elapsed(r):
        return (float(r["last_ms"])-float(r["ttft_ms"]))/1000
    def rate(r):
        return (int(r["visible"])-1)/elapsed(r)
    first=rows[0]
    pooled = (total("visible")-len(rows))/sum(map(elapsed,rows))
    rates = list(map(rate,rows))
    follow = sum(int(x["visible"]) for x in rows[1:])*1000/sum(float(x["last_ms"]) for x in rows[1:])
    print(first["label"],"prefill TTFT wall",
          *(round(x,3) for x in (float(first["prefill_ms"])/1000,float(first["ttft_ms"])/1000,float(first["process_s"]))),
          "pooled min median max",*(round(v,3) for v in (pooled,min(rates),median(rates),max(rates))),
          "follow-up",round(follow,3),"min64",min(float(r["min64_tps"]) for r in rows))
    if not agent:
        margin=min((int(r["visible"])-1)*1000/300-elapsed(r)*1000 for r in rows)
        print("minimum margin ms",round(margin,4))
    print("rounds proposed accepted rollbacks expert and KV bytes",*(total(k) for k in (
        "rounds","proposals","accepted","rollbacks","expert_bytes","kv_bytes")))
    print("widths", [sum(int(v["rounds"]) for v in events if int(v["width"])==w) for w in WIDTHS],
          "sum verify ms",round(sum(float(v["verify_ms"]) for v in events),3))


def check():
    trials = read(B/"v59-trials.csv")
    profiles = read(B/"v59-hardware.csv")
    chunks = read(B/"v59-chunks.csv")
    forecasts = read(B/"v59-forecast.csv")
    waits = read(B/"v59-waits.csv")
    assert len(waits)==6
    buckets = read(B/"v59-rounds.csv")
    assert len(trials)==20 and len({x["pid"] for x in trials})==4
    assert len(profiles)==8 and len(chunks)==20
    for name,agent,active in CASES:
        task = "agent" if agent else "fixed"
        group = [r for r in trials if r["label"]==name]
        ref = [r for r in read(B/"v58-controls.csv") if r["case"]==task]
        assert len(group)==(4 if agent else 6) and len(set(r["pid"] for r in group))==1
        samples = [r for r in profiles if r["label"]==name]
        assert {r["phase"] for r in samples}=={"prefill","first_reply"}
        for r in samples:
            assert int(r["sweep_bytes"])==(29192355840 if agent else 17515413504)
            assert int(r["sweep_copies"])==(60 if agent else 36)
        segments = [r for r in chunks if r["label"]==name]
        ends = [68864,132352,176128,192256,192384,192574] if agent else [68864,119552,149760,150000]
        assert [int(r["pos"]) for r in segments]==ends
        timings = [0]+[float(r["time"]) for r in segments]+[float(group[0]["prefill_ms"])/1000]
        assert all(a<b for a,b in zip(timings,timings[1:]))
        events = [v for v in buckets if v["label"]==name]
        predicted = [f for f in forecasts if f["case"]==task and f["rate"]=="250" and
                     f["gated"]=="1" and int(f["weight_pct"])==(50 if active else 0)]
        assert len(predicted)==len(group)
        for turn,(row,old,forecast) in enumerate(zip(group,ref,predicted,strict=True)):
            assert int(row["seed"])==16+turn and row["binary_sha256"]==SHA
            assert int(row["shape_q8"])==1 and int(row["wide_q4"])==active
            assert float(row["draw_weight"])==(.5 if active else 0)
            assert int(row["free"])>=640*2**20
            assert all(row[k]==old[k] for k in ("case","cached","evaluated","visible","eos","output_ids_sha256"))
            if not active:
                assert all(row[k]==old[k] for k in ("expert_bytes","kv_bytes","rounds","accepted","rollbacks"))
            widths = [x for x in events if int(x["run"])==turn]
            hist = {int(x["width"]):int(x["rounds"]) for x in widths}
            assert set(hist)<=set(WIDTHS) and len(hist)==len(widths)
            assert sum(hist.values())==int(row["rounds"])
            assert sum((w-1)*c for w,c in hist.items())==int(row["proposals"])
            assert sum(int(x["accepted"]) for x in widths)==int(row["accepted"])
            assert all(0<float(x["verify_ms"])<=float(x["total_ms"]) for x in widths)
            if any(int(forecast[f"w{w}"])!=hist.get(w,0) for w in WIDTHS):
                print("width forecast differs",name,turn,"forecast and measured",
                      [int(forecast[f"w{w}"]) for w in WIDTHS],[hist.get(w,0) for w in WIDTHS])
        if agent:
            history=[r for r in waits if r["label"]==name]
            assert [int(r["known_rows"]) for r in history]==[600,744,744]
            for number,(r,turn) in enumerate(zip(history,group[1:],strict=True),1):
                assert int(r["turn"])==number and int(r["known_rows"])<=int(r["evaluated"])
                assert float(r["known_ms"])>0 and float(r["remaining_ms"])>0
                assert r["ttft_ms"]==turn["ttft_ms"] and r["evaluated"]==turn["evaluated"]
                assert abs(float(r["known_ms"])+float(r["remaining_ms"])-float(r["ttft_ms"]))<.0001
        summary(group,events,agent,active)


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("enable assertions and optionally export")
    if sys.argv[1:]:
        export()
    check()
