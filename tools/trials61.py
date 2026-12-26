"""Check v61 replays against the archived transcripts or audit public tables."""
from datetime import datetime, timedelta
import json
import re
from pathlib import Path
import sys

from compare18 import compare
from down61 import save
from opening58 import B, WIDTHS, process, read, request_rows, signatures
import trials59
from trials60 import HEAT, STABLE, BINARY as PRIOR_SHA

BINARY = "7da8191794f11bb998c829c160270a3ecbdb787a1ec2b38fc443ca49ec7c7cbe"
RUNS = [
    ("agent61-cache-down61", True, True),
    ("agent60-cache-base61", True, False),
    ("v61-base61", False, False),
    ("v61-down61", False, True),
    ("v61-down61b", False, True),
    ("v61-base61b", False, False),
]


def source(agent):
    return HEAT if agent else "v60-zip60"


def validate(name, agent, enabled):
    root, meta = process(name)
    prior = source(agent)
    old, ref = process(prior)
    assert meta["sha256"] == BINARY and ref["sha256"] == PRIOR_SHA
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
        assert report["zip_down"]==enabled and report["protected_per_layer"]==0
        assert report["expert_capacity"]==8243 and report["turns"][-1]["occupied"]==199194
        for before,after in zip(read(old/"turns.csv"), read(root/"turns.csv"),strict=True):
            assert all(before[k]==after[k] for k in "turn task passed input added cached occupied visible eos".split())
    else:
        assert expected[expected.index("--expert-keep")+1]=="96"
        expected[expected.index("--expert-keep")+1]="0"
    if enabled:
        expected.insert(expected.index("--zip-q8")+1,"--zip-down")
    assert expected==meta["args"][1:]
    assert expected[expected.index("--expert-keep")+1]=="0"
    assert signatures(root,"zip_down=")==(["zip_down=1"] if enabled else [])
    compare([prior,name], agent=agent, ignore=("--zip-down","96","0"), draft_rows={prior:26624,name:26624})
    for key in ("shape_q8=", "zip_q8=", "draw_weight=", "wide_q4=", "future_sweep ", "draft_shadow=",
                "sweep_space=", "widths_123468 ", "kv_misses=", "cached="):
        assert signatures(root,key)==signatures(old,key), key
    assert signatures(root,"expert_cache ")==[s.replace("keep=96 ","keep=0 ") for s in signatures(old,"expert_cache ")]
    if agent:
        assert signatures(root,"bank_steps=")==signatures(old,"bank_steps=")
    loaded = json.loads(Path(f"results/v61-loaded-{name}.json").read_text(encoding="utf-8-sig"))
    records = json.loads(Path("results/v61-files.json").read_text(encoding="utf-8-sig"))
    assert len(loaded)==5 and loaded==[r["Path"] for r in records[-5:]]
    assert [(Path(r["Path"]).name,r["Hash"].lower()) for r in records]==[
        (r["file"],r["sha256"]) for r in read(B/"v58-artifacts.csv")]
    return [dict(**r,zip_q8=1,protected=0,zip_down=int(enabled)) for r in request_rows(name,root,meta,agent,True)]


def export():
    last = None
    for name,agent,_ in RUNS:
        root, meta = process(name)
        started = datetime.fromisoformat(meta["started"])
        assert last is None or started > last
        assert meta["wall"]>0 and ("--fresh" in meta["args"] or "--agent-session" in meta["args"])
        last = started+timedelta(seconds=meta["wall"])
        control,_ = process(next(label for label,a,_ in RUNS if a==agent))
        for key in ("expert_cache ", "bank_steps=", "kv_misses=", "widths_123468 "):
            assert signatures(root,key)==signatures(control,key)
    # Both arms use the v59 Q4 and draw flags. Only zip_down changes.
    zipped = {name:enabled for name,_,enabled in RUNS}
    def validate_trial(name,agent,active):
        assert active
        return validate(name,agent,zipped[name])
    # Record whole-device samples separately from WDDM process accounting.
    def publish(table, rows):
        if table=="hardware":
            for sample in rows:
                root = Path("results",sample["label"])
                before = (root/"before.txt").read_text()
                assert "NVIDIA GeForce RTX 3090" in before and "WDDM" in before
                used,capacity = map(int,re.search(r"(\d+)MiB\s*/\s*(\d+)MiB",before).groups())
                gpu = read(root/"gpu.csv")
                sample.update(driver=re.search(r"KMD Version:\s*([\d.]+)",before)[1],
                              before_free_mib=capacity-used,
                              peak_device_mib=max(int(list(row.values())[1]) for row in gpu))
        save(table,rows)
    trials59.export([(name,agent,True) for name,agent,_ in RUNS],validate_trial,publish)


def check():
    rows, events, samples, chunks, waits = [read(B/f"v61-{suffix}.csv") for suffix in
                                           ("trials", "rounds", "hardware", "chunks", "waits")]
    assert len(rows)==sum(4 if agent else 6 for _,agent,_ in RUNS)
    assert len(set(r["pid"] for r in rows))==len(RUNS)
    assert len(samples)==len(RUNS)*2 and len(waits)==3*sum(a for _,a,_ in RUNS)
    bycase = {}
    for name,agent,enabled in RUNS:
        def group(table, label=name):
            return [r for r in table if r["label"]==label]
        data = group(rows)
        old = group(read(B/"v60-trials.csv"),source(agent))
        same = bycase.setdefault(agent,data)
        assert len(data)==(4 if agent else 6) and len(set(r["pid"] for r in data))==1
        for i,(row,ref,current) in enumerate(zip(data,old,same,strict=True)):
            assert row["binary_sha256"]==BINARY and int(row["zip_down"])==enabled
            assert int(row["wide_q4"])==int(row["shape_q8"])==int(row["zip_q8"])==1
            assert float(row["draw_weight"])==0.5 and int(row["protected"])==0
            assert int(row["free"])>=640*2**20 and int(row["seed"])==16+i
            assert all(row[k]==ref[k] for k in STABLE if agent or k!="expert_bytes")
            assert all(row[k]==current[k] for k in STABLE)
            assert 0 < float(row["ttft_ms"]) < float(row["last_ms"])
        bywidth = group(events)
        for curr,prior in zip(bywidth,group(read(B/"v60-rounds.csv"),source(agent)),strict=True):
            assert all(curr[k]==prior[k] for k in ("run","width","rounds","accepted"))
            assert int(curr["width"]) in WIDTHS and 0<float(curr["verify_ms"])<=float(curr["total_ms"])
        ends = [68864,132352,176128,192256,192384,192574] if agent else [68864,119552,149760,150000]
        assert [int(c["pos"]) for c in group(chunks)]==ends
        times = [0]+[float(c["time"]) for c in group(chunks)]+[float(data[0]["prefill_ms"])/1000]
        assert all(x<y for x,y in zip(times,times[1:]))
        assert sum(int(r["visible"]) for r in data)==(4515 if agent else 2131)
        assert [int(r["eos"]) for r in data]==([0,1,1,1] if agent else [1]*6)
        for i,row in enumerate(data):
            bins = [r for r in bywidth if int(r["run"])==i]
            assert sum(int(r["rounds"]) for r in bins)==int(row["rounds"])
            assert sum(int(r["accepted"]) for r in bins)==int(row["accepted"])
            assert sum((int(r["width"])-1)*int(r["rounds"]) for r in bins)==int(row["proposals"])
        assert {r["phase"] for r in group(samples)}=={"prefill","first_reply"}
        for r in group(samples):
            assert r["driver"]=="621.47" and r["link"]=="3x8"
            assert int(r["before_free_mib"]) >= 23000 and 0 < int(r["peak_device_mib"]) <= 24576
            assert int(r["sweep_bytes"])==(29192355840 if agent else 17515413504)
            assert int(r["sweep_copies"])==(60 if agent else 36)
        if agent:
            assert [int(r["known_rows"]) for r in group(waits)]==[600,744,744]
            for r,t in zip(group(waits),data[1:],strict=True):
                assert r["ttft_ms"]==t["ttft_ms"] and r["evaluated"]==t["evaluated"]
                assert abs(float(r["known_ms"])+float(r["remaining_ms"])-float(r["ttft_ms"]))<.0001
        trials59.summary(data,bywidth,agent,True)
    for agent in (True,False):
        for enabled in (False,True):
            selection = [r for name,a,e in RUNS if a==agent and e==enabled for r in group(rows,name)]
            fresh = [r for r in selection if r["prefill_ms"]]
            seconds = [(float(r["last_ms"])-float(r["ttft_ms"]))/1000 for r in selection]
            counts = [int(r["visible"])-1 for r in selection]
            rates = [n/t for n,t in zip(counts,seconds,strict=True)]
            worst = selection[rates.index(min(rates))]
            print("agent" if agent else "fixed","candidate" if enabled else "control",
                  "n",len(fresh),"mean prefill TTFT wall",
                  *(round(sum(float(r[k]) for r in fresh)/len(fresh)/scale,3)
                    for k,scale in [("prefill_ms",1000),("ttft_ms",1000),("process_s",1)]),
                  "pooled",round(sum(counts)/sum(seconds),3),"worst",worst["label"],worst["seed"],min(rates))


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
