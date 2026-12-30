"""Paired Q5 / v223 benchmark ledger. Keep per-start timings and evidence."""
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median, mean
import sys

from dynamic225 import ROOT, read
from panels229 import resources
from review225 import export
from storage226 import save


def counters(label):
    folder = ROOT / label
    log = (folder/"log.txt").read_text().splitlines()
    def fields(key):
        return [dict(re.findall(r"(\w+)=([0-9.]+)",s)) for s in log if s.startswith(key)]
    sample = resources(label)
    with (folder/"gpu.csv").open() as f:
        power = [(datetime.strptime(r["timestamp"],"%Y/%m/%d %H:%M:%S.%f"),float(r["power.draw [W]"]))
                 for r in csv.DictReader(f,skipinitialspace=True)]
    energy = sum((q[0]-p[0]).total_seconds()*(q[1]+p[1])/2 for p,q in zip(power,power[1:]))
    device, = fields("device_weights=")
    init, = fields("bank_init ")
    sweep, = fields("sweep_space=")
    budget = [int(r["free"]) for k in ("diagnostic=","run=") for r in fields(k) if "free" in r]
    assert min(budget)>=640*2**20 and sample["min_available_GiB"]>=16
    sample.update(device, **sweep,init_slots=init["slots"],min_sample_free_MiB=min(budget)/2**20,
                  sampled_gpu_joules=energy,power_span_s=(power[-1][0]-power[0][0]).total_seconds(),
                  misses=sum(int(v["misses"]) for v in fields("bank_steps=")),
                  expert_bytes=sum(int(v["link_bytes"]) for v in fields("bank_steps=")),
                  kv_bytes=sum(int(v["kv_link_bytes"]) for v in fields("kv_misses=")))
    return sample


def summarize(label, fixed, turns):
    data = ROOT/label
    meta = json.loads((data/"identity.json").read_text())
    if "-fixed-" in label:
        rows = list(read(label))
        fixed.extend(rows)
        ms = [float(r["elapsed_ms"]) for r in rows]
        tokens = sum(int(r["visible"]) for r in rows)
        times = [float(r["ttft_ms"]) for r in rows]
        rates = [(int(r["visible"])-1)*1000/t for r,t in zip(rows,ms)]
        prefill = float(rows[0]["prefill_ms"])/1000
        seconds = sum(ms)/1000
        prompt = rows[0]["prompt_sha256"]
        follow = checks = ""
    else:
        rows = list(export([label]))
        turns.extend(rows)
        times = [float(r["ttft_ms"]) for r in rows]
        tokens = sum(int(r["visible"]) for r in rows)
        rates = [float(r["visible_tps"]) for r in rows]
        prefill = rows[0]["prefill_s"]
        follow = rows[0]["followup_tps"]
        seconds = sum(float(r["last_ms"])-t for r,t in zip(rows,times))/1000
        assert abs((tokens-len(rows))/seconds-rows[0]["pooled_tps"])<.01
        checks = sum(r["passed"]=="True" for r in rows)
        root = ROOT/(label+"-inputs")
        files = sorted(f for f in root.glob("*.txt") if f.stem.startswith(("action-","turn-0","result-","system")))
        assert len(files)==15
        prompt = sha256(b"".join(sha256(f.read_bytes()).digest() for f in files)).hexdigest()
    rounds = sum(int(r["rounds"]) for r in rows)
    return dict(name=label,binary=meta["sha256"],prompt=prompt,load_ms=rows[0]["load_ms"],
                prefill_s=prefill,cold_ttft_ms=times[0],median_warm_ttft_ms=median(times[1:]),
                visible=tokens,seconds=seconds,pooled_tps=(tokens-len(rows))/seconds,
                min_reply_tps=min(rates),followup_tps=follow,checks=checks,
                accepted=sum(int(r["accepted"]) for r in rows),
                proposed=sum(int(r.get("proposals",r.get("proposed"))) for r in rows),
                rounds=rounds,visible_per_round=tokens/rounds,wall_s=meta["wall"])


def report(prefix, labels):
    fixed,turns = [],[]
    starts = [summarize(label,fixed,turns) for label in labels]
    telemetry = [counters(label) for label in labels]
    for key in ("-fixed-","-cache-"):
        rows = [r for r in starts if key in r["name"]]
        if not rows:
            continue
        assert len({r["prompt"] for r in rows})==1
        for sha in sorted(set(r["binary"] for r in rows)):
            series = [r for r in rows if r["binary"]==sha]
            probes = [r for r in (fixed if key=="-fixed-" else turns)
                      if r["name"] in {s["name"] for s in series}]
            for i,probe in enumerate(probes):
                first = probes[i%(6 if key=="-fixed-" else 4)]
                for field in ("ids_sha256","output_sha256","eos","rounds","accepted","visible"):
                    assert probe[field]==first[field],(field,i)
            print(key,sha[:8],len(series),mean(r["prefill_s"] for r in series),
                  sum(r["visible"] for r in series)-len(probes),sum(r["seconds"] for r in series),
                  min(r["min_reply_tps"] for r in series))
    for kind,items in (("starts",starts),("resources",telemetry),("fixed",fixed),("review",turns)):
        if items:
            save(f"{prefix}-{kind}.csv",items)


if __name__=="__main__":
    if not __debug__ or len(sys.argv)<3:
        raise SystemExit("Pass a fresh output prefix and run labels. Enable assertions.")
    report(sys.argv[1],sys.argv[2:])
