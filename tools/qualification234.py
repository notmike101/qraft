"""Compare long-context Q5 starts in both orders, plus independent task validation."""
import csv
import json
import re
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev
from runs233 import ROOT, counters, report, save

Q5 = "3228c9f5dd2be5406884007b9967757cecea5745e88b1d5542c98cf7348bef3e"
OLD = "371b7c085d2bc6875e6191957120485495b402b712090001766f1739057b5cc0"
ORDER = ["q233-fixed-a","q233-cache-a","ref234-cache-a","ref234-fixed-a",
         "ref234-fixed-b","ref234-cache-b","q234-cache-b","q234-fixed-b"]


def opening(label):
    root = ROOT/(label+"-inputs")
    files = sorted(f for f in root.glob("*.txt") if f.stem.startswith(("action-","result-","turn-0")))
    assert len(files)>1
    return sha256(b"".join(sha256(f.read_bytes()).digest() for f in files)).hexdigest()


def read(folder,file):
    with (folder/file).open() as f:
        return list(csv.DictReader(f))


def identify(label, candidate=Q5):
    run = ROOT/label
    info = json.loads((run/"identity.json").read_text())
    assert info["code"]==0
    assert info["sha256"]==(OLD if label.startswith(("ref","q223")) else candidate)
    return [a for a in info["args"][1:] if not a.endswith("-inputs")]


def path(label):
    log = (ROOT/label/"log.txt").read_text().splitlines()
    def fields(key):
        return [t for t in log if t.startswith(key)]
    rows = fields("run=")
    tokens = fields("generated_ids ")
    times = fields("per_round_ms ")
    assert len(rows)==len(tokens)==len(times)==(6 if "-fixed-" in label else 4)
    for i,(line,t,ms) in enumerate(zip(rows,tokens,times,strict=True)):
        r = dict(re.findall(r"(\w+)=([\d.]+)",line))
        n = int(r["visible"])
        assert int(r["seed"])==16+i and n==len(t.split())-1 and int(r["free"])>=640*2**20
        yield dict(name=label,turn=i,ids=sha256(t.encode()).hexdigest(),
                   **{k:int(r[k]) for k in ("visible","eos","seed","rounds","proposals","accepted","rollbacks","fallbacks")},
                   draft_ms=float(ms.split()[1]),verify_ms=float(ms.split()[2]))


def paired(order=ORDER,candidate=Q5):
    out=[]
    for case in ("fixed","cache"):
        labels = [l for l in order if f"-{case}-" in l]
        assert len(labels)==4 and all(identify(l,candidate)==identify(labels[0],candidate) for l in labels)
        if case=="cache":
            assert len({opening(l) for l in labels})==1
        for i,l in enumerate(labels):
            gold = labels[0] if i in (0,3) else f"q223-{case}-223-a"
            if case=="fixed":
                assert (ROOT/l/"out.txt").read_bytes()==(ROOT/gold/"out.txt").read_bytes()
            else:
                for t in range(4):
                    f = f"answer-{t}.txt"
                    assert (ROOT/l/f).read_bytes()==(ROOT/gold/f).read_bytes()
            for r,g in zip(path(l),path(gold),strict=True):
                for key in g:
                    if key not in ("name","draft_ms","verify_ms"):
                        assert r[key]==g[key],(l,gold,key)
                out.append(r)
    return out


def heldout(case, version=234, candidate=Q5):
    old,new = f"q223-{case}-223-a-full",f"q{version}-{case}-a"
    assert opening(old)==opening(new) and identify(old)==identify(new,candidate)
    for label in (old,new):
        folder = ROOT/label
        agent = json.loads((folder/"agent.json").read_text())
        assert agent["input_tokens"]==dict(batch=194007,mail=195398)[case]
        for turn,record in zip(read(folder,"turns.csv"),path(label),strict=True):
            assert int(turn["visible"])==record["visible"] and int(turn["rounds"])==record["rounds"]
            yield dict(case=case,name=label,opening=opening(label),prefill_s=agent["prefill_s"],
                       pooled_tps=agent["pooled_visible_tps"],followup_tps=agent["followup_request_tps"],
                       wall_s=agent["wall_s"],ids_sha256=record["ids"],
                       answer_sha256=sha256((folder/f"answer-{turn['turn']}.txt").read_bytes()).hexdigest(),
                       **turn)



def telemetry(label):
    # Low-utilization stretches during the approximate prefill interval.
    # The board sample clock and the application timer are not synchronized.
    folder=ROOT/label
    logs=(folder/"log.txt").read_text().splitlines()
    start=next(float(re.search(r"load_ms=([\d.]+)",s)[1])/1000 for s in logs if s.startswith("diagnostic="))
    end=start+next(float(s.split("=")[1])/1000 for s in logs if s.startswith("prefill_ms="))
    with (folder/"gpu.csv").open() as f:
        records=list(csv.DictReader(f,skipinitialspace=True))
    def time(r):
        return datetime.strptime(r["timestamp"],"%Y/%m/%d %H:%M:%S.%f")
    samples=[((time(r)-time(records[0])).total_seconds(),float(r["utilization.gpu [%]"])) for r in records]
    busy=[u for t,u in samples if start<=t<end]
    intervals=[]
    for (t,u),(n,_) in zip(samples,samples[1:]):
        if start<=t<end and u<50:
            if intervals and intervals[-1][-1]==t:
                intervals[-1][-1]=n
            else:
                intervals.append([t,n])
    host=read(folder,"host.csv")
    def link(key):
        v=[(float(s["seconds"]),int(s[key])) for s in host if s[key] and int(s[key])>=0]
        return sum((d-b)*(a+c)/2 for (b,a),(d,c) in zip(v,v[1:]))/2**20
    return dict(label=label,approx_start=start,approx_end=end,mean_prefill_util_pct=mean(busy),
                below_50_s=sum(b-a for a,b in intervals),
                shortfalls_over_2s=" ".join(f"{a:.1f}-{b:.1f}" for a,b in intervals if b-a>=2),
                sampled_rx_GiB=link("gpu_rx_KiBs"),sampled_tx_GiB=link("gpu_tx_KiBs"))



def paging(label, source):
    with (ROOT/label/"gpu.csv").open() as f:
        gpu=list(csv.DictReader(f,skipinitialspace=True))
    def stamp(value):
        return datetime.strptime(value,"%Y/%m/%d %H:%M:%S.%f")
    start,end=stamp(gpu[0]["timestamp"]),stamp(gpu[-1]["timestamp"])
    selected=[r for r in source if start<=stamp(r["time"])<=end]
    assert selected
    def integral(key):
        return sum(float(b[key])*(stamp(b["time"])-stamp(a["time"])).total_seconds()
                   for a,b in zip(selected,selected[1:]))
    return dict(label=label,first_sample=selected[0]["time"],last_sample=selected[-1]["time"],
                samples=len(selected),system_page_reads=round(integral("reads_s")),
                pages_in=round(integral("pages_in_s")),disk_read_bytes=round(integral("disk_bytes_s")),
                peak_page_reads_s=max(int(r["reads_s"]) for r in selected))


def aggregate(root,rows,version=234,candidate=Q5,name='v35-Q5'):
    starts = read(root,f"v{version}-starts.csv")
    review = read(root,f"v{version}-review.csv")
    for case in ("fixed","cache"):
        for sha in (OLD,candidate):
            series = [r for r in starts if f"-{case}-" in r["name"] and r["binary"]==sha]
            names = {s["name"] for s in series}
            times = [float(s["prefill_s"]) for s in series]
            turns = [r for r in rows if r["name"] in names]
            checks = [r for r in review if r["name"] in names and r["turn"]!="0"]
            rounds = sum(r["rounds"] for r in turns)
            visible = sum(r["visible"] for r in turns)
            assert len(series)==2 and len(turns)==(12 if case=="fixed" else 8)
            yield dict(case=case,model=("v223" if sha==OLD else name),starts=len(series),
                       mean_prefill_s=mean(times),sd_prefill_s=stdev(times),
                       mean_wall_s=mean(float(s["wall_s"]) for s in series),
                       min_reply=min(float(s["min_reply_tps"]) for s in series),
                       visible=visible,rounds=rounds,visible_per_round=visible/rounds,
                       accept=sum(r["accepted"] for r in turns)/sum(r["proposals"] for r in turns),
                       draft_ms=sum(r["draft_ms"]*r["rounds"] for r in turns)/rounds,
                       verify_ms=sum(r["verify_ms"]*r["rounds"] for r in turns)/rounds,
                       pooled_tps=(visible-len(turns))/sum(float(s["seconds"]) for s in series),
                       followup_tps=(sum(int(r["visible"]) for r in checks)*1000/
                                     sum(float(r["last_ms"]) for r in checks)) if checks else "")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    rows=paired()
    independent=[r for c in ("batch","mail") for r in heldout(c)]
    report("benchmarks/v234",ORDER)
    save("benchmarks/v234-draws.csv",rows)
    save("benchmarks/v234-holdouts.csv",independent)
    save("benchmarks/v234-independent-memory.csv",[counters(l) for l in dict.fromkeys(r["name"] for r in independent)])
    save("benchmarks/v234-utilization.csv",[telemetry(label) for label in ORDER])
    samples=read(ROOT,"paging234.csv")
    save("benchmarks/v234-paging.csv",[paging(label,samples) for label in ORDER[5:]])
    save("benchmarks/v234-aggregate.csv",list(aggregate(Path("benchmarks"),rows)))
