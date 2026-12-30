"""Validate Qraft's draft skip experiment, with or without private traces."""
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
from pathlib import Path
import re
from statistics import median
import sys
from typing import Callable

from compare18 import compare
from opening58 import B, WIDTHS, process, read, request_rows, signatures
from replay62 import REF, save
import trials59
from trials60 import STABLE
from trials61 import BINARY as PRIOR_SHA

BINARY = "c34cfd88b57f3c60079861cc4a29a7b4f0e1df48ac1d57de962b91740379b8f3"
RUNS = [
    ("agent62-cache-skip62", True, True),
    ("agent61-cache-base62", True, False),
    ("v62-base62", False, False),
    ("v62-skip62", False, True),
    ("v62-skip62b", False, True),
    ("v62-base62b", False, False),
    ("agent61-cache-base62b", True, False),
    ("agent62-cache-skip62b", True, True),
]


def source(agent):
    return REF["agent" if agent else "fixed"]


@dataclass(frozen=True)
class Series:
    version: int
    runs: list
    binary: str
    reference: str
    source: Callable[[bool],str]
    flags: tuple
    writer: Callable[[str,list],None]
    inherited: tuple = ()
    schedule: Callable = None
    reference_version: int = None
    control_schedule: Callable = None
    common: tuple = ()
    flag_value: str | None = None

    @property
    def arguments(self):
        if self.flag_value is None:
            return self.flags
        assert self.flags and self.flags[-1]=="--paired-experts"
        assert self.flag_value in ("down","both") and len(set(self.flags))==len(self.flags)
        return (*self.flags,self.flag_value)

    @property
    def previous(self):
        return self.reference_version or self.version-1

    @property
    def changes_policy(self):
        return "--tail-skip" in self.flags


SKIPS = Series(62, RUNS, BINARY, PRIOR_SHA, source, ("--tail-skip",), save)


def validate(name, agent, enabled, series=SKIPS):
    tail = enabled or not series.changes_policy
    root, meta = process(name)
    prior = series.source(agent)
    old, ref = process(prior)
    assert meta["sha256"]==series.binary and ref["sha256"]==series.reference
    expected = ref["args"][1:]
    if agent:
        expected[expected.index("--agent-session")+1] = str(root)+"-inputs"
        frozen = Path("results/agent57-cache-packed-inputs")
        actual = Path(expected[expected.index("--agent-session")+1])
        snapshot = lambda path: {p.name:p.read_bytes() for p in path.iterdir() if p.is_file()}
        assert snapshot(frozen)==snapshot(actual)
        assert (root/"out.txt").read_bytes()==Path("results/agent57-cache-packed/out.txt").read_bytes()
        report = json.loads((root/"agent.json").read_bytes())
        assert report["input_tokens"]==192574 and report["source_files"]==74
        assert report["tail_skip"]==tail and report["protected_per_layer"]==0
        assert report["expert_capacity"]==8243 and report["turns"][-1]["occupied"]==199194
        for before,after in zip(read(old/"turns.csv"),read(root/"turns.csv"),strict=True):
            assert all(before[k]==after[k] for k in "turn task passed input added cached occupied visible eos".split())
    if enabled or series.common:
        base = "--zip-down" if series.changes_policy else "--tail-skip"
        at = expected.index(series.inherited[-1] if series.inherited else base)+1
        expected[at:at] = (*series.common,*(series.arguments if enabled else ()))
    assert expected==meta["args"][1:]
    assert expected[expected.index("--expert-keep")+1]=="0"
    for flag in series.inherited:
        key = flag[2:].replace("-","_")
        assert expected.count(flag)==1 and signatures(root,key+"=")==signatures(old,key+"=")==[key+"=1"]
        if agent:
            assert report[key]
    for flag in series.common:
        key = flag[2:].replace("-","_")
        assert expected.count(flag)==1 and signatures(root,key+"=")==[key+"=1"]
        if agent:
            assert report[key]
    for flag in series.flags:
        key = flag[2:].replace("-","_")
        # Only the final switch can carry a separate value.
        valued = series.flag_value is not None and flag==series.flags[-1]
        value = series.flag_value if valued else "1"
        assert signatures(root,key+"=")==([key+"="+value] if enabled else [])
        if agent:
            assert report[key]==(enabled if not valued else (value if enabled else "off"))
    assert signatures(root,"tail_skip=")==(["tail_skip=1"] if tail else [])
    compare([prior,name],agent=agent,ignore=(*series.arguments,*series.common),draft_rows={prior:26624,name:26624})
    schedule = series.schedule if enabled else series.control_schedule
    planned = schedule(agent).logs if schedule else {}
    for key in ("shape_q8=", "zip_q8=", "zip_down=", "draw_weight=", "wide_q4=", "future_sweep ",
                "draft_shadow=", "sweep_space=", "expert_cache ", "cached=", "four_windows=", "six_windows=","eight_windows=","ten_windows="):
        assert signatures(root,key)==planned.get(key,signatures(old,key)), key
    if not agent or not enabled or not series.changes_policy:
        for key in ("bank_steps=", "kv_misses=", "widths_123468 "):
            assert signatures(root,key)==signatures(old,key)
    loaded = json.loads(Path(f"results/v{series.version}-loaded-{name}.json").read_text(encoding="utf-8-sig"))
    records = json.loads(Path(f"results/v{series.version}-files.json").read_text(encoding="utf-8-sig"))
    assert len(loaded)==5 and loaded==[r["Path"] for r in records[-5:]]
    assert [(Path(r["Path"]).name,r["Hash"].lower()) for r in records]==[
        (r["file"],r["sha256"]) for r in read(B/"v58-artifacts.csv")]
    rows = request_rows(name,root,meta,agent,True)
    skips = [dict(x.split("=") for x in line.split()[1:]) for line in signatures(root,"tail_skips ")]
    assert len(skips)==(len(rows) if tail else 0)
    init, = signatures(root,"host_workers=")
    model_ms = float(re.search(r"model_ms=([\d.]+)",init)[1])
    moved, = signatures(root,"relocate ")
    relocated = dict(x.split("=") for x in moved.split()[1:])
    phases = signatures(root,"per_round_ms ")
    fallbacks = [int(re.search(r"fallbacks=(\d+)",line)[1]) for line in signatures(root,"run=")]
    assert len(fallbacks)==len(rows)
    total_visible = sum(r["visible"] for r in rows)
    for i,(row,phase) in enumerate(zip(rows,phases,strict=True)):
        values = [round(float(n)*int(row["rounds"]),6) for n in phase.split()[1:]]
        row.update(dict(zip(("draft_ms","verify_ms","sample_ms","rollback_ms","publish_ms"),values,strict=True)))
        if tail:
            assert int(skips[i]["run"])==i
        row.update(model_ms=model_ms if not i else "",
                   relocate_host=relocated["host"] if not i else "",
                   relocate_d2d=relocated["d2d"] if not i else "",
                   after_prefill_ms=round(row["ttft_ms"]-row["prefill_ms"],5) if not i else "",
                   process_tps=round(total_visible/meta["wall"],6) if not i else "",
                   visible_tps=round(1000*(row["visible"]-1)/(row["last_ms"]-row["ttft_ms"]),6),
                   request_tps=round(1000*row["visible"]/row["last_ms"],6),fallbacks=fallbacks[i])
        row.update(zip_q8=1,zip_down=1,protected=0,tail_skip=int(tail),
                   skips=int(skips[i]["count"]) if tail else 0,
                   skipped_ms=float(skips[i]["elapsed_ms"]) if tail else 0)
        row.update({flag[2:].replace("-","_"):1 for flag in (*series.inherited,*series.common)})
        row.update({flag[2:].replace("-","_"):int(enabled) for flag in series.flags})
    if agent:
        assert report["bypassed"]==sum(r["skips"] for r in rows)
    return rows


def export(series=SKIPS):
    last = None
    for name,agent,enabled in series.runs:
        root,meta = process(name)
        started = datetime.fromisoformat(meta["started"])
        assert last is None or started>last
        assert meta["wall"]>0 and ("--fresh" in meta["args"] or "--agent-session" in meta["args"])
        last = started+timedelta(seconds=meta["wall"])
        first = next(label for label,a,e in series.runs if (a,e)==(agent,enabled))
        control,_ = process(first)
        for key in ("expert_cache ","bank_steps=","kv_misses=","widths_123468 "):
            assert signatures(root,key)==signatures(control,key)
    enabled = {name:on for name,_,on in series.runs}
    def validate_trial(name,agent,active):
        assert active
        return validate(name,agent,enabled[name],series)
    def publish(table, rows):
        if table=="hardware":
            for sample in rows:
                root = Path("results",sample["label"])
                before = (root/"before.txt").read_text()
                assert "NVIDIA GeForce RTX 3090" in before and "WDDM" in before
                used,capacity = map(int,re.search(r"(\d+)MiB\s*/\s*(\d+)MiB",before).groups())
                gpu = read(root/"gpu.csv")
                sample.update(driver=re.search(r"KMD Version:\s*([\d.]+)",before)[1],
                              before_free_mib=capacity-used,peak_device_mib=max(int(list(r.values())[1]) for r in gpu))
        series.writer(table,rows)
    trials59.export([(name,agent,True) for name,agent,_ in series.runs],validate_trial,publish)


def check(series=SKIPS):
    rows,events,samples,chunks,waits = [read(B/f"v{series.version}-{suffix}.csv") for suffix in
        ("trials","rounds","hardware","chunks","waits")]
    plans = read(B/"v62-tails.csv")
    prior_rows = read(B/f"v{series.previous}-trials.csv")
    assert len(rows)==sum(4 if agent else 6 for _,agent,_ in series.runs)
    assert len(set(r["pid"] for r in rows))==len(series.runs)
    assert len(samples)==len(series.runs)*2 and len(waits)==3*sum(a for _,a,_ in series.runs)
    controls = {}
    for name,agent,enabled in series.runs:
        def group(table, label=name):
            return [r for r in table if r["label"]==label]
        data = group(rows)
        old = group(prior_rows,series.source(agent))
        tail = enabled or not series.changes_policy
        same = controls.setdefault((agent,enabled),data)
        assert len(data)==(4 if agent else 6) and len(set(r["pid"] for r in data))==1
        bywidth = group(events)
        for i,(row,ref,current) in enumerate(zip(data,old,same,strict=True)):
            assert row["binary_sha256"]==series.binary and int(row["tail_skip"])==tail
            assert all(int(row[flag[2:].replace("-","_")])==enabled for flag in series.flags)
            assert all(int(row[flag[2:].replace("-","_")])==1 for flag in (*series.inherited,*series.common))
            if not series.changes_policy:
                assert all(row[k]==ref[k] for k in (*STABLE,"skips","fallbacks"))
            assert all(int(row[k])==1 for k in ("wide_q4","shape_q8","zip_q8","zip_down"))
            assert float(row["draw_weight"])==0.5 and int(row["protected"])==0
            assert int(row["free"])>=640*2**20 and int(row["seed"])==16+i
            assert all(row[k]==ref[k] for k in STABLE[:7])
            assert all(row[k]==current[k] for k in (*STABLE,"skips"))
            assert 0<float(row["ttft_ms"])<float(row["last_ms"])
            elapsed = float(row["last_ms"])-float(row["ttft_ms"])
            assert abs(float(row["visible_tps"])*elapsed/1000-(int(row["visible"])-1))<.00001
            assert abs(float(row["request_tps"])*float(row["last_ms"])/1000-int(row["visible"]))<.0002
            if not i:
                assert 0<float(row["model_ms"])<float(row["load_ms"])
                assert int(row["relocate_host"])>0 and int(row["relocate_d2d"])>0
                assert abs(float(row["after_prefill_ms"])+float(row["prefill_ms"])-float(row["ttft_ms"]))<.0001
                assert abs(float(row["process_tps"])*float(row["process_s"])-sum(int(s["visible"]) for s in data))<.0002
            assert int(row["rounds"])+int(row["accepted"])==int(row["visible"])+int(row["eos"])-1
            assert int(row["kv_bytes"])%8192==0 and int(row["expert_bytes"])>0
            bins = [r for r in bywidth if int(r["run"])==i]
            assert len(bins)==len(set(int(r["width"]) for r in bins))
            assert all(int(r["width"]) in WIDTHS and 0<float(r["verify_ms"])<=float(r["total_ms"]) for r in bins)
            assert sum(int(r["rounds"]) for r in bins)==int(row["rounds"])
            assert sum(int(r["accepted"]) for r in bins)==int(row["accepted"])
            assert sum((int(r["width"])-1)*int(r["rounds"]) for r in bins)==int(row["proposals"])
            assert abs(sum(float(r["verify_ms"]) for r in bins)-float(row["verify_ms"]))<.001
            total = sum(float(row[k]) for k in ("draft_ms","verify_ms","sample_ms","rollback_ms","publish_ms"))
            assert abs(sum(float(r["total_ms"]) for r in bins)-total)<.004
            assert 0<=int(row["rollbacks"])<=sum(int(r["rounds"]) for r in bins if int(r["width"])>1)
            singles = [r for r in bins if r["width"]=="1"]
            assert int(row["skips"])<=sum(int(r["rounds"]) for r in singles)
            if tail and agent:
                assert 0<int(row["skips"]) and 0<float(row["skipped_ms"])<=float(singles[0]["total_ms"])
            else:
                assert int(row["skips"])==float(row["skipped_ms"])==0
                assert all(row[k]==ref[k] for k in STABLE)
            plan, = [r for r in plans if r["case"]==row["case"] and int(r["turn"])==i and
                     r["policy"]==("guard" if tail else "control") and r["chain"]=="1"]
            print(name,i,"predicted/actual skips and rounds",plan["skips"],row["skips"],plan["rounds"],row["rounds"])
        ends = [68864,132352,176128,192256,192384,192574] if agent else [68864,119552,149760,150000]
        schedule = series.schedule if enabled else series.control_schedule
        if schedule:
            ends = schedule(agent).ends
        assert [int(c["pos"]) for c in group(chunks)]==ends
        times = [0]+[float(c["time"]) for c in group(chunks)]+[float(data[0]["prefill_ms"])/1000]
        assert all(x<y for x,y in zip(times,times[1:]))
        assert sum(int(r["visible"]) for r in data)==(4515 if agent else 2131)
        assert [int(r["eos"]) for r in data]==([0,1,1,1] if agent else [1]*6)
        assert {r["phase"] for r in group(samples)}=={"prefill","first_reply"}
        for r in group(samples):
            assert r["driver"]=="621.47" and r["link"]=="3x8"
            assert int(r["before_free_mib"])>=23000 and 0<int(r["peak_device_mib"])<=24576
            # Each sweep loads the host layers and restores two banks.
            sweeps = len(ends) - (2 if agent else 1)
            copies = sweeps*(15 if agent else 12)
            assert int(r["sweep_bytes"])==copies*486539264
            assert int(r["sweep_copies"])==copies
        if agent:
            assert [int(r["known_rows"]) for r in group(waits)]==[600,744,744]
            for r,t in zip(group(waits),data[1:],strict=True):
                assert r["ttft_ms"]==t["ttft_ms"] and r["evaluated"]==t["evaluated"]
                assert abs(float(r["known_ms"])+float(r["remaining_ms"])-float(r["ttft_ms"]))<.0001
        trials59.summary(data,bywidth,agent,True)
    for (agent,enabled) in controls:
        selected = [r for name,a,e in series.runs if a==agent and e==enabled for r in group(rows,name)]
        fresh = [r for r in selected if r["prefill_ms"]]
        seconds = [(float(r["last_ms"])-float(r["ttft_ms"]))/1000 for r in selected]
        counts = [int(r["visible"])-1 for r in selected]
        rates = [n/t for n,t in zip(counts,seconds,strict=True)]
        worst = selected[rates.index(min(rates))]
        follow = [r for r in selected if not r["prefill_ms"]]
        print("agent" if agent else "fixed","candidate" if enabled else "control",
              "n",len(fresh),"mean prefill TTFT wall",
              *(round(sum(float(r[k]) for r in fresh)/len(fresh)/scale,3)
                for k,scale in [("prefill_ms",1000),("ttft_ms",1000),("process_s",1)]),
              "pooled",round(sum(counts)/sum(seconds),3),"median",round(median(rates),3),
              "worst",worst["label"],worst["seed"],round(min(rates),3),
              "follow",round(sum(int(r["visible"]) for r in follow)*1000/sum(float(r["last_ms"]) for r in follow),3),
              "under 300",sum(t<300 for t in rates))
        print("mean draft, target, sampling, rollback, publish ms",
              *(round(sum(float(r[k]) for r in selected)/len(fresh),3)
                for k in ("draft_ms","verify_ms","sample_ms","rollback_ms","publish_ms")))
        if agent:
            budget = sum(counts)/len(fresh)/300
            verify = sum(float(r["verify_ms"]) for r in selected)/len(fresh)/1000
            print("budget at 300, target-only excess s",round(budget,3),round(verify-budget,3))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        export()
    elif len(sys.argv)==2:
        print(validate(*next(run for run in RUNS if run[0]==sys.argv[1]))[0]["prefill_ms"])
        sys.exit()
    else:
        assert len(sys.argv)==1
    check()
