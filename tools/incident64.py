"""Audit the held-out pytest incident. The public check needs no source checkout or GPU."""
import contextlib
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable
import io
import json
from pathlib import Path
import re
import sys

from agent_report import summary
from compare18 import compare
from opening58 import B, digest, process, read, signatures
from pytest_case import feedback
from route64 import save
from trials64 import BINARY

RUNS = ["agent63-pytest-control64","agent64-pytest-paired64","agent64-pytest-paired64b","agent63-pytest-control64b"]
FROZEN = Path("results/agent63-pytest-count64b-inputs")


@dataclass(frozen=True)
class Incident:
    version: int
    binary: str
    runs: list
    controls: tuple
    options: tuple
    frozen: Path
    paths: tuple
    files: int
    tokens: int
    turns: int
    evaluate: Callable
    write: Callable
    protected: int = 0

    def flags(self,label):
        # Reverse the full order for the second pass. Each arm adds one switch.
        if not self.options:
            assert self.runs==[label]
            return {}
        assert len(self.runs)==2*(1+len(self.options))
        pos = self.runs.index(label)
        arm = min(pos,len(self.runs)-1-pos)
        return {key:int(i<arm) for i,key in enumerate(self.options)}


PYTEST = Incident(64,BINARY,RUNS,("agent63-cache-base64","agent64-cache-paired64"),("pair_routes",),
                  FROZEN,("_pytest/","pluggy/"),28,194313,4,feedback,save)


def snapshot(root):
    return {f.name:f.read_bytes() for f in root.iterdir() if f.is_file()}


def hash_inputs(items):
    return digest(json.dumps({k:digest(v) for k,v in items.items()},sort_keys=True).encode())


def measure(label,case=PYTEST):
    root,meta = process(label)
    flags = case.flags(label)
    assert meta["sha256"]==case.binary
    _,original = process(case.controls[int(any(flags.values()))])
    expected = original["args"][1:]
    inputs = Path(str(root)+"-inputs")
    expected[expected.index("--agent-session")+1] = str(inputs)
    expected[expected.index("--runs")+1] = str(case.turns)
    expected[expected.index("--max-new")+1] = "768" if case.turns==6 else "1536"
    for key in case.options[1:]:
        if flags[key]:
            expected.insert(expected.index("--width-ms"),"--"+key.replace("_","-"))
    assert meta["args"][1:]==expected
    initial = snapshot(case.frozen)
    files = snapshot(inputs)
    assert set(files)-set(initial)=={f"turn-{i}.txt" for i in range(1,case.turns)}
    assert all(files[k]==v for k,v in initial.items())
    assert set(k for k in initial if k.startswith("turn-"))=={"turn-0.txt"}
    with contextlib.redirect_stdout(io.StringIO()):
        data = summary(label, persist=False)
    assert data["source_files"]==case.files and data["input_tokens"]==case.tokens
    assert data["cap"]==(case.tokens+8192+255)//256*256
    assert data["protected_per_layer"]==case.protected
    for key,value in flags.items():
        assert data[key]==bool(value)
        assert signatures(root,key+"=")==([key+"=1"] if value else [])
    loaded = json.loads(Path(f"results/v{case.version}-loaded-{label}.json").read_bytes())
    records = json.loads(Path(f"results/v{case.version}-files.json").read_bytes())
    assert [Path(p).name.lower() for p in loaded]==[r["file"].lower() for r in read(B/"v58-artifacts.csv")[-5:]]
    assert [Path(p) for p in loaded]==[Path(r["Path"]) for r in records[-5:]]
    assert [(Path(r["Path"]).name,r["Hash"].lower()) for r in records]==[
        (r["file"],r["sha256"]) for r in read(B/"v58-artifacts.csv")]
    history = hash_inputs(initial)
    turns = data["turns"]
    ids = signatures(root,"generated_ids ")
    timing = signatures(root,"per_round_ms ")
    widths = signatures(root,"widths_123468 ")
    live = signatures(root,"run=")
    checks = json.loads((root/"checks.json").read_bytes())
    def number(prefix,key):
        return float(re.search(fr"{key}=([\d.]+)",signatures(root,prefix)[0])[1])
    for i,(t,out,phase,w,r,check) in enumerate(zip(turns,ids,timing,widths,live,checks,strict=True)):
        counts = list(map(int,w.split()[1:]))
        assert sum(counts)==t["rounds"]
        assert sum((k-1)*v for k,v in zip((1,2,3,4,6,8),counts,strict=True))==t["proposed"]
        text = (root/f"answer-{i}.txt").read_text(encoding="utf-8")
        verdict,message = case.evaluate(i,text)
        assert verdict=={k:check[k] for k in verdict}
        if i<case.turns-1:
            assert message.encode()==files[f"turn-{i+1}.txt"]
        row = dict(label=label,pid=meta["pid"],binary=case.binary,**flags,history=history,
                   inputs=hash_inputs(files),output_ids=digest(out.encode()),answer=digest(text.encode()),
                   tokenization_ms=number("agent_tokens=","tokenize_ms") if not i else "",
                   model_ms=number("host_workers=","model_ms") if not i else "",
                   load_ms=data["load_ms"] if not i else "",prefill_s=data["prefill_s"] if not i else "",
                   process_s=data["wall_s"] if not i else "",peak_gpu_mib=data["peak_gpu_MiB"],
                   peak_dedicated_mib=data["peak_dedicated_MiB"],peak_shared_mib=data["peak_shared_MiB"],
                   min_host_free_gib=data["min_host_free_GiB"],peak_rx_mibs=data["peak_rx_MiBs"],
                   median_watts=data["median_active_watts"],tool_ms=check.get("tool_ms",""),**t)
        row.update(zip(("draft_ms","verify_ms","sample_ms","rollback_ms","publish_ms"),
                       [round(float(v)*t["rounds"],6) for v in phase.split()[1:]],strict=True))
        row.update({f"w{k}":v for k,v in zip((1,2,3,4,6,8),counts)})
        row.update({k:int(re.search(fr"{k}=(\d+)",r)[1]) for k in ("seed","rollbacks","fallbacks")})
        yield row


def export(case=PYTEST):
    compare(case.runs,agent=True,ignore=tuple("--"+key.replace("_","-") for key in case.options),
            draft_rows=dict.fromkeys(case.runs,26624),agent_turns=case.turns)
    last = None
    rows = []
    for name in case.runs:
        root,meta = process(name)
        began = datetime.fromisoformat(meta["started"])
        assert last is None or began>last
        last = began+timedelta(seconds=meta["wall"])
        rows.extend(measure(name,case))
    case.write("incident",rows)
    case.write("incident-files",json.loads((case.frozen/"manifest.json").read_bytes()))


def check(case=PYTEST):
    n = case.turns
    source = read(B/f"v{case.version}-incident-files.csv")
    assert len({r["sha256"] for r in source})==len(source)==case.files
    assert all(r["path"].startswith(case.paths) for r in source)
    rows = read(B/f"v{case.version}-incident.csv")
    assert len(rows)==len(case.runs)*n and [r["label"] for r in rows[::n]]==case.runs
    assert len({r["pid"] for r in rows})==len(case.runs)
    same = ("turn task passed input added cached occupied visible eos seed bypassed accepted proposed rounds "
            "misses expert_bytes kv_bytes rollbacks fallbacks history inputs output_ids answer w1 w2 w3 w4 w6 w8")
    def total(items,k):
        return sum(float(r[k]) for r in items)
    def stream(items):
        return 1000*(total(items,"visible")-len(items))/(total(items,"last_ms")-total(items,"ttft_ms"))
    for index,label in enumerate(case.runs):
        series = rows[index*n:index*n+n]
        for i,r in enumerate(series):
            assert r["label"]==label and all(int(r[k])==v for k,v in case.flags(label).items())
            assert all(r[k]==rows[i][k] for k in same.split())
            assert int(r["turn"])==i and int(r["seed"])==16+i and r["binary"]==case.binary
            assert float(r["free_MiB"])>=640 and int(r["fallbacks"])==0
            assert int(r["input"])+int(r["visible"])==int(r["occupied"])
            assert int(r["input"])==(int(series[i-1]["occupied"]) if i else 0)+int(r["added"])
            assert 0<float(r["ttft_ms"])<float(r["last_ms"])
            assert abs(float(r["visible_tps"])-stream([r]))<1e-5
            assert int(r["rounds"])==sum(int(r[f"w{k}"]) for k in (1,2,3,4,6,8))
            assert int(r["proposed"])==sum(int(r[f"w{k}"])*(k-1) for k in (1,2,3,4,6,8))
        assert int(series[0]["input"])==case.tokens and int(series[-1]["occupied"])<=case.tokens+8192
        print(label,series[0]["prefill_s"],series[0]["ttft_ms"],series[0]["process_s"],
              round(stream(series),4),[t["passed"] for t in series])
    for index,label in enumerate(case.runs[:len(case.options)+1]):
        side = [r for r in rows if case.flags(r["label"])==case.flags(label)]
        assert len(side)==2*n
        cold = side[::n]
        warm = [r for r in side if r["turn"]!="0"]
        print("arm",index,"mean",
              {k:round(total(cold,k)/2,4) for k in ("model_ms","load_ms","tokenization_ms","prefill_s","ttft_ms","process_s")},
              "pooled",round(stream(side),4),"follow",round(1000*total(warm,"visible")/total(warm,"last_ms"),4),
              "min free",min(float(r["free_MiB"]) for r in side))
        print("per session",{k:round(total(side,k)/2,4) for k in
               ("visible","rounds","accepted","proposed","rollbacks","bypassed","expert_bytes","kv_bytes","verify_ms","draft_ms")})


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        export()
    else:
        assert len(sys.argv)==1
    check()
