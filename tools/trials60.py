"""Verify v60 traces locally or recompute the published paired measurements."""
from datetime import datetime, timedelta
from pathlib import Path
import json
import sys

from compare18 import compare
from opening58 import B, WIDTHS, read, process, request_rows, signatures
import trials59
from zip60 import save

BINARY = "613839c19329d57b4beafdd880eceb9c6843d815cbddd5bdcacbeaaf60506af3"
# The last field selects four-position projections. Only HEAT clears the static reservation.
HEAT = "agent60-cache-heat60"
RUNS = [
    ("agent60-cache-zip60", True, True),
    ("agent59-cache-base60", True, False),
    ("v60-base60", False, False),
    ("v60-zip60", False, True),
    ("v60-zip60b", False, True),
    ("v60-base60b", False, False),
    (HEAT, True, True),
]
STABLE = ("case", "seed", "cached", "evaluated", "visible", "eos", "output_ids_sha256",
          "rounds", "proposals", "accepted", "rollbacks", "expert_bytes", "kv_bytes")


def prior(agent):
    return "agent59-cache-plan59" if agent else "v59-plan"


def validate_heat():
    source = "agent60-cache-zip60"
    root, meta = process(HEAT)
    old, ref = process(source)
    args = ref["args"][1:]
    assert args[args.index("--expert-keep")+1]=="96"
    args[args.index("--expert-keep")+1] = "0"
    args[args.index("--agent-session")+1] = str(root)+"-inputs"
    assert args==meta["args"][1:] and meta["sha256"]==ref["sha256"]==BINARY
    compare([source,HEAT],agent=True,ignore=("96","0"),draft_rows={source:26624,HEAT:26624})
    before = json.loads((old/"agent.json").read_bytes())
    report = json.loads((root/"agent.json").read_bytes())
    assert report["protected_per_layer"]==0 and report["expert_capacity"]==before["expert_capacity"]==8243
    for key in ("shape_q8","wide_q4","draw_weight","zip_q8","input_tokens","source_files"):
        assert report[key]==before[key]
    assert signatures(root,"expert_cache ")==[s.replace("keep=96 ","keep=0 ") for s in signatures(old,"expert_cache ")]
    for key in ("zip_q8=","wide_q4=","draw_weight=","shape_q8=","sweep_space=","future_sweep ","draft_shadow="):
        assert signatures(root,key)==signatures(old,key)
    policies = [r for r in read(B/"v60-policies.csv") if r["policy"]=="keep-0"]
    for i,(a,b) in enumerate(zip(before["turns"],report["turns"],strict=True)):
        assert all(a[k]==b[k] for k in ("turn","task","passed","input","added","cached","occupied","visible","eos"))
        assert sum(int(r["misses"]) for r in policies if int(r["turn"])==i)==b["misses"]
        assert sum(int(r["bytes"]) for r in policies if int(r["turn"])==i)==b["expert_bytes"]
    return request_rows(HEAT,root,meta,True,True)


def validate(name, agent, active):
    zipped = next(enabled for label, _, enabled in RUNS if label==name)
    assert active
    group = validate_heat() if name==HEAT else trials59.verify(name, agent, active, binary=BINARY, zip_q8=zipped)
    root, meta = process(name)
    ref, meta59 = process(prior(agent))
    assert meta59["sha256"] == trials59.SHA
    keys = ("widths_123468 ", "kv_misses=", "cached=")
    if name!=HEAT:
        labels = [prior(agent),name]
        compare(labels, agent=agent, ignore=("--zip-q8",), draft_rows=dict.fromkeys(labels,26624))
        keys += ("expert_cache ", "bank_steps=")
    for key in keys:
        assert signatures(root,key) == signatures(ref,key), key
    if agent:
        # Check every tool response against the frozen session, including stdout bytes.
        canonical = Path("results/agent57-cache-packed-inputs")
        actual = Path(meta["args"][meta["args"].index("--agent-session")+1])
        snapshot = lambda path: {p.name:p.read_bytes() for p in path.iterdir() if p.is_file()}
        assert snapshot(canonical)==snapshot(actual)
        assert (root/"out.txt").read_bytes() == Path("results/agent57-cache-packed/out.txt").read_bytes()
    loaded = json.loads(Path(f"results/v60-loaded-{name}.json").read_text(encoding="utf-8-sig"))
    records = json.loads(Path("results/v60-files.json").read_text(encoding="utf-8-sig"))
    assert len(loaded)==5 and loaded==[r["Path"] for r in records[-5:]]
    assert [(Path(r["Path"]).name,r["Hash"].lower()) for r in records]==[
        (r["file"],r["sha256"]) for r in read(B/"v58-artifacts.csv")]
    for r in group:
        r["zip_q8"] = int(zipped)
        r["protected"] = 0 if name==HEAT else 96
    return group


def independent():
    last = None
    for label,_,_ in RUNS:
        _, meta = process(label)
        start = datetime.fromisoformat(meta["started"])
        assert last is None or start>last
        assert meta["wall"]>0 and meta["sha256"]==BINARY
        assert "--fresh" in meta["args"] or "--agent-session" in meta["args"]
        last = start+timedelta(seconds=meta["wall"])


def fixed_results(rows, enabled):
    labels = [name for name,agent,zipped in RUNS if not agent and zipped==enabled]
    assert len(labels)==2
    data = [r for r in rows if r["label"] in labels]
    assert len(data)==12 and sum(int(r["visible"]) for r in data)==4262
    assert all(int(r["eos"])==1 for r in data)
    first = [r for r in data if r["prefill_ms"]]
    assert len(first)==2
    seconds = [(float(r["last_ms"])-float(r["ttft_ms"]))/1000 for r in data]
    count = [int(r["visible"])-1 for r in data]
    rates = [n/t for n,t in zip(count,seconds,strict=True)]
    pooled = sum(count)/sum(seconds)
    mean = [sum(float(r[k]) for r in first)/2 for k in ("prefill_ms","ttft_ms","process_s")]
    lowest = rates.index(min(rates))
    print("worst fixed reply",data[lowest]["label"],data[lowest]["seed"],
          "margin ms",round(1000*(count[lowest]/300-seconds[lowest]),5))
    print("fixed zip",enabled,"mean prefill, TTFT, wall s",round(mean[0]/1000,4),round(mean[1]/1000,4),
          round(mean[2],4),"pooled",round(pooled,5),"slowest",round(min(rates),5),
          "over 300",sum(r>=300 for r in rates),"fixed streaming pass",pooled>=316 and min(rates)>=300)


def check():
    rows = read(B/"v60-trials.csv")
    samples = read(B/"v60-hardware.csv")
    waits = read(B/"v60-waits.csv")
    chunks = read(B/"v60-chunks.csv")
    widths = read(B/"v60-rounds.csv")
    control = read(B/"v59-trials.csv")
    before = read(B/"v59-rounds.csv")
    assert len(rows)==36 and len(set(r["pid"] for r in rows))==7
    assert len(waits)==9 and len(chunks)==34 and len(samples)==14
    assert len(widths)==sum(sum(r["label"]==prior(agent) for r in before) for _,agent,_ in RUNS)
    for name,agent,zipped in RUNS:
        def group(source, label=name):
            return [r for r in source if r["label"]==label]
        data = group(rows)
        assert len(data)==(4 if agent else 6) and len(set(r["pid"] for r in data))==1
        for i,(row,old) in enumerate(zip(data,group(control, prior(agent)),strict=True)):
            assert row["binary_sha256"]==BINARY and int(row["zip_q8"])==zipped
            assert int(row["wide_q4"])==int(row["shape_q8"])==1 and float(row["draw_weight"])==0.5
            assert int(row["free"])>=640*2**20 and int(row["seed"])==16+i
            assert int(row["protected"])==(0 if name==HEAT else 96)
            assert all(row[k]==old[k] for k in STABLE if name!=HEAT or k!="expert_bytes")
            if name==HEAT:
                parts = [r for r in read(B/"v60-policies.csv") if r["policy"]=="keep-0" and int(r["turn"])==i]
                assert len(parts)==2 and sum(int(r["bytes"]) for r in parts)==int(row["expert_bytes"])
            assert 0 < float(row["ttft_ms"]) < float(row["last_ms"])
        bywidth = group(widths)
        for curr,old in zip(bywidth,group(before,prior(agent)),strict=True):
            assert all(curr[k]==old[k] for k in ("run","width","rounds","accepted"))
            assert int(curr["width"]) in WIDTHS and 0<float(curr["verify_ms"])<=float(curr["total_ms"])
        ends = [68864,132352,176128,192256,192384,192574] if agent else [68864,119552,149760,150000]
        assert [int(c["pos"]) for c in group(chunks)]==ends
        times = [0]+[float(c["time"]) for c in group(chunks)]+[float(data[0]["prefill_ms"])/1000]
        assert all(x<y for x,y in zip(times,times[1:]))
        assert {r["phase"] for r in group(samples)}=={"prefill","first_reply"}
        for r in group(samples):
            assert int(r["sweep_bytes"])==(29192355840 if agent else 17515413504)
            assert int(r["sweep_copies"])==(60 if agent else 36)
        if agent:
            assert [int(r["known_rows"]) for r in group(waits)]==[600,744,744]
            for i,(r,t) in enumerate(zip(group(waits),data[1:],strict=True),1):
                assert int(r["turn"])==i and r["ttft_ms"]==t["ttft_ms"] and r["evaluated"]==t["evaluated"]
                assert abs(float(r["known_ms"])+float(r["remaining_ms"])-float(r["ttft_ms"]))<.0001
        trials59.summary(data, bywidth, agent, True)
    fixed_results(rows,False)
    fixed_results(rows,True)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        independent()
        trials59.export([(n,a,True) for n,a,_ in RUNS],validate,save)
    elif len(sys.argv)==2:
        name,agent,_ = next(run for run in RUNS if run[0]==sys.argv[1])
        validate(name,agent,True)
        sys.exit(0)
    elif len(sys.argv)!=1:
        raise SystemExit("pass an archive label, export or no arguments")
    check()
