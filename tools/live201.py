"""Verify live v201 agent audits against the frozen review and v198 GPU predictions."""
import hashlib
import json
from pathlib import Path
import sys

from compare16 import process, signatures
from compare18 import compare
from opening58 import B, digest, read, request_rows
from phase198 import LABEL, CALIBRATION, replay
from tiles94 import save

BINARY = "55016c5729a4099941066b5a582af245e49749c8404d58a6476b07ad203c0fbd"
SOURCE = "agent147-cache-keep192"
ARMS = ("blend","control","row_once")
FLAGS = {"control":[], "row_once":["--row-aging"], "blend":["--row-aging","--phase-aging"]}
ROOT = Path("results")


def label(arm,stage):
    return f"agent201-cache-{arm}-{stage}"


def expected(arm):
    return [r for r in read(B/"v198-phase.csv") if r["policy"]==arm]


def routes(path,folder):
    from demand21 import read_routes
    ordered = hashlib.sha256()
    data = read_routes(path,(folder/"log.txt").read_text(),json.loads((folder/"agent.json").read_bytes()),
                       protected=0,ordered=ordered)
    return ordered.hexdigest(),data


def audit(arm,folder,name):
    import numpy as np
    prior = {r["item"]:r["sha256"] for r in read(B/"v126-checks.csv")}
    ref = ROOT/(LABEL+"-routes.bin")
    assert digest(ref.read_bytes())==prior["verification_routes"]
    assert digest((ROOT/"v4-answers/routing.bin").read_bytes())==CALIBRATION
    draw = digest((ROOT/(name+"-draws.csv")).read_bytes())
    assert draw==prior["draws"],draw
    trace = ROOT/(name+"-routes.bin")
    ordered,(seq,cap,cost,budget,observed,p,h) = routes(trace,folder)
    original,(base,slots,old_cost,old_budget,_,old_p,old_h) = routes(ref,ROOT/LABEL)
    assert ordered==original and budget==old_budget
    for a,b in zip((cap,cost,p,h,*seq),(slots,old_cost,old_p,old_h,*base),strict=True):
        assert np.array_equal(a,b)
    # The audit reports cumulative directory faults at the input boundary
    # and at turn end. Early counts are reconstructed from the ordered trace.
    known = np.zeros_like(observed)
    lines = signatures(folder,"input_faults turn=")
    assert len(lines)==3
    for i,line in enumerate(lines,1):
        head,turn,*counts = line.split()
        assert turn==f"turn={i}" and len(counts)==40
        known[i] = list(map(int,counts))
    fills = np.zeros((8,40),np.int64)
    early = np.zeros_like(fills)
    for phase,step,width,miss in replay(seq,cap,(p+.001*h)/1.001,arm):
        fills[phase] += miss
        if step<8:
            early[phase] += miss
    assert np.array_equal(fills[::2],known)
    assert np.array_equal(fills[1::2],observed-known)
    layers = []
    for r in expected(arm):
        t,l = int(r["turn"]),int(r["layer"])
        for i,key in enumerate(("input","verify")):
            assert fills[2*t+i,l]==int(r[key+"_fills"])
            assert early[2*t+i,l]==int(r[key+"_first8"])
        layers.append(dict(policy=arm,turn=t,layer=l,slots=cap[l],expert_bytes=cost[l],
                           input_fills=known[t,l],verify_fills=observed[t,l]-known[t,l],
                           replay_first8_input=early[2*t,l],replay_first8_verify=early[2*t+1,l]))
    proof = dict(policy=arm,routes_sha256=digest(trace.read_bytes()),ordered_sha256=ordered,
                 draws_sha256=draw,outputs_sha256=digest((folder/"out.txt").read_bytes()),
                 capacity=int(cap.sum()),used_bytes=int(cap@cost),misses=int(observed.sum()),
                 payload_bytes=int((observed@cost).sum()))
    print(proof)
    return proof,layers


def verify(arm,stage="audit"):
    name = label(arm,stage)
    folder,meta = process(name)
    old,ref = process(SOURCE)
    assert meta["sha256"]==BINARY
    expected_args = ref["args"][1:]
    expected_args[expected_args.index("--agent-session")+1] = str(folder)+"-inputs"
    expected_args[expected_args.index("--wide-q4"):expected_args.index("--wide-q4")] = FLAGS[arm]
    extra = FLAGS[arm].copy()
    if stage=="audit":
        trace = ["--audit-draws",str(ROOT/(name+"-draws.csv")),"--audit-experts",str(ROOT/(name+"-routes.bin"))]
        at = expected_args.index("--width-ms")
        expected_args[at:at] = trace
        extra.extend(trace)
    assert expected_args==meta["args"][1:],meta["args"]
    compare([SOURCE,name],True,extra,draft_rows={SOURCE:26624,name:26624})
    assert (folder/"out.txt").read_bytes()==(ROOT/"agent57-cache-packed/out.txt").read_bytes()
    def checks(path):
        tasks = json.loads((path/"checks.json").read_bytes())
        assert len(tasks)==4 and all(t["passed"] and all(t["checks"].values()) for t in tasks)
        return [{k:v for k,v in t.items() if k!="tool_ms"} for t in tasks]
    assert checks(folder)==checks(old)
    report = json.loads((folder/"agent.json").read_bytes())
    assert report["row_aging"]==(arm!="control") and report["phase_aging"]==(arm=="blend")
    assert signatures(folder,"phase_aging=")==(["phase_aging=1 bytes=81920"] if arm=="blend" else [])
    assert report["input_tokens"]==192574 and report["source_files"]==74 and report["all_visible"]==4515
    assert report["turns"][-1]["occupied"]==199194 and report["min_reported_free_MiB"]>=640
    assert report["expert_capacity"]==8243 and report["protected_per_layer"]==0
    for key in ("cached=","widths_123468 ","kv_misses=","future_sweep ","expert_cache ","eight_windows="):
        assert signatures(folder,key)==signatures(old,key),key
    loaded = json.loads((ROOT/f"v201-loaded-{name}.json").read_text(encoding="utf-8-sig"))
    records = json.loads((ROOT/"v201-files.json").read_text(encoding="utf-8-sig"))
    assert len(loaded)==5 and sorted(loaded)==sorted(r["Path"] for r in records[-5:])
    assert [(Path(r["Path"]).name,r["Hash"].lower()) for r in records]==[
        (r["file"],r["sha256"]) for r in read(B/"v58-artifacts.csv")]
    rows = request_rows(name,folder,meta,True,True)
    known = [dict(field.split("=") for field in line.split()) for line in signatures(folder,"known_rows=")]
    assert [int(r["known_rows"]) for r in known]==[600,744,744]
    phases = [line.split()[1:] for line in signatures(folder,"per_round_ms ")]
    assert len(phases)==4 and all(len(row)==5 for row in phases)
    placements = read(B/"v126-placement.csv")
    pred = expected(arm)
    for i,(before,after,row) in enumerate(zip(read(old/"turns.csv"),read(folder/"turns.csv"),rows,strict=True)):
        assert all(before[k]==after[k] for k in
                   "turn task passed input added cached occupied visible eos rounds proposed accepted kv_bytes".split())
        assert before["passed"]=="True" and row["expert_bytes"]==after["expert_bytes"]
        assert (old/f"answer-{i}.txt").read_bytes()==(folder/f"answer-{i}.txt").read_bytes()
        n = [int(r["input_fills"])+int(r["verify_fills"]) for r in pred[40*i:40*i+40]]
        assert sum(n)==int(after["misses"])
        assert sum(x*int(placements[i*40+l]["expert_bytes"]) for l,x in enumerate(n))==int(row["expert_bytes"])
        row.update(policy=arm,stage=stage,misses=after["misses"],passed=after["passed"])
        row["known_ms"] = float(known[i-1]["known_ms"]) if i else ""
        for k,v in zip(("draft","verify","sample","rollback","publish"),phases[i],strict=True):
            row[k+"_ms"] = round(float(v)*int(row["rounds"]),6)
        del row["shape_q8"]
    return rows

def export(stages):
    from clocks68 import samples,summarize
    from trials58 import hardware
    layers,proofs,rows,hw,runs = [],[],[],[],[]
    for stage,order in stages:
        for arm in order:
            name = label(arm,stage)
            group = verify(arm,stage)
            rows.extend(group)
            hw.extend(hardware(name,group[0]))
            runs.append((name,True,arm=="blend"))
            if stage=="audit":
                proof,details = audit(arm,ROOT/name,name)
                proofs.append(proof)
                layers.extend(details)
    assert len({p["ordered_sha256"] for p in proofs})==1
    assert len({p["outputs_sha256"] for p in proofs})==1
    save(201,"proofs",proofs)
    save(201,"layers",layers)
    save(201,"trials",rows)
    save(201,"hardware",hw)
    clock = list(samples(201,runs))
    save(201,"clocks",clock)
    save(201,"clock-summary",list(summarize(clock,runs,"phase_aging")))


def metrics(rows):
    assert len(rows)==4 and [int(r["seed"]) for r in rows]==list(range(16,20))
    def total(k,start=0):
        return sum(float(r[k]) for r in rows[start:])
    assert [int(total(k)) for k in ("visible","rounds","proposals","accepted","rollbacks")]==[
        4515,2429,3012,2085,615]
    assert int(total("kv_bytes"))==445474*8192
    assert all(int(r["cached"])>0 and 0<float(r["known_ms"])<float(r["ttft_ms"]) for r in rows[1:])
    assert int(rows[0]["cached"])==0 and int(rows[0]["evaluated"])==192574
    assert all(int(r["free"])>=640*2**20 and str(r["passed"])=="True" for r in rows)
    wait = total("ttft_ms",1)
    stream = total("last_ms")-total("ttft_ms")
    follow = total("last_ms",1)
    first = rows[0]
    return dict(load=float(first["load_ms"])/1000,tokenize=float(first["tokenize_ms"]),
                prefill=float(first["prefill_ms"])/1000,cold=float(first["ttft_ms"])/1000,
                stream=stream/1000,rate=4511000/stream,follow=follow/1000,follow_rate=2979000/follow,
                wait=wait/3,known=total("known_ms",1),verify=total("verify_ms"),draft=total("draft_ms"),
                wall=float(first["process_s"]),min_free=min(int(r["free"]) for r in rows)/2**20,
                worst=min((int(r["visible"])-1)*1000/(float(r["last_ms"])-float(r["ttft_ms"])) for r in rows))


def check(stages,*,verbose=True):
    from collections import Counter
    proofs = read(B/"v201-proofs.csv")
    assert [r["policy"] for r in proofs]==list(ARMS)
    assert all(len({r[key] for r in proofs})==1 for key in
               ("ordered_sha256","draws_sha256","outputs_sha256","capacity","used_bytes"))
    assert len({r["routes_sha256"] for r in proofs})==3
    layers = iter(read(B/"v201-layers.csv"))
    totals = {}
    for arm,proof in zip(ARMS,proofs,strict=True):
        slots = read(B/"v126-placement.csv")
        counts = Counter()
        for slot,p in zip(slots,expected(arm),strict=True):
            r = next(layers)
            assert [r[k] for k in ("policy","turn","layer")]==[arm,slot["turn"],slot["layer"]]
            assert r["slots"]==slot["capacity"] and r["expert_bytes"]==slot["expert_bytes"]
            t = int(r["turn"])
            for phase in ("input","verify"):
                assert r[phase+"_fills"]==p[phase+"_fills"]
                assert r["replay_first8_"+phase]==p[phase+"_first8"]
                counts[t,"misses"]+=int(r[phase+"_fills"])
                counts[t,"expert_bytes"]+=int(r[phase+"_fills"])*int(r["expert_bytes"])
        totals[arm]=counts
        assert sum(counts[t,"misses"] for t in range(4))==int(proof["misses"])
        assert sum(counts[t,"expert_bytes"] for t in range(4))==int(proof["payload_bytes"])
    assert next(layers,None) is None
    rows = iter(read(B/"v201-trials.csv"))
    results = {}
    for stage,order in stages:
        for arm in order:
            name = label(arm,stage)
            trial = [next(rows) for _ in range(4)]
            for t,r in enumerate(trial):
                assert r["label"]==name and r["policy"]==arm and r["stage"]==stage
                assert r["binary_sha256"]==BINARY
                for key in ("misses","expert_bytes"):
                    assert int(r[key])==totals[arm][t,key]
            assert [r["output_ids_sha256"] for r in trial]==[
                r["output_ids_sha256"] for r in read(B/"v192-trials.csv") if r["label"]==SOURCE]
            result = metrics(trial)
            results[name] = result
            if verbose:
                print(name,*(f"{k}={v:.4f}" for k,v in result.items()))
    assert next(rows,None) is None
    hw = read(B/"v201-hardware.csv")
    clock = read(B/"v201-clock-summary.csv")
    assert len(hw)==len(clock)==2*len(results)
    for a,b in zip(hw,clock,strict=True):
        assert a["label"]==b["label"] and a["phase"]==b["phase"]
        assert a["label"] in results and int(a["min_available"])>=16384*2**20
        assert float(a["gpu_pct"])==float(b["gpu_median"])
    return results


STAGES = [("audit",ARMS),("a",("control","blend","row_once")),("b",("row_once","blend","control"))]


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    args = sys.argv[1:]
    if args==["audits"]:
        for arm in ARMS:
            metrics(verify(arm))
            name = label(arm,"audit")
            audit(arm,ROOT/name,name)
    elif args and args[0] in ARMS:
        arm = args[0]
        stage = args[1] if len(args)>1 else "audit"
        group = verify(arm,stage)
        print(metrics(group))
        if stage=="audit":
            name = label(arm,stage)
            audit(arm,ROOT/name,name)
    else:
        if args==["export"]:
            export(STAGES)
        elif args:
            raise SystemExit("Expected export, an arm and stage, or no arguments.")
        check(STAGES)
