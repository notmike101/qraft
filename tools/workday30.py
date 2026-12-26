"""Audit three long conversations and isolate protection policy on one identical history."""
import json
from pathlib import Path
import subprocess
import sys
from agent_dashboard import evidence
from agent_report import summary
from compare16 import process, signatures
from hot_case import feedback, PRIOR
from suite22 import rate

root=Path("results")
sessions={"ledger":"agent30-ledger-live","rollout":"agent30-rollout-live",
          "hot":"agent30-hot-live","hot16":"agent30-hot16-live"}

def inspect(label,case):
    folder,meta=process(label)
    data=summary(label,persist=False)
    source=root/(label+"-inputs")
    contract=(source/"case.txt").read_text()
    assert contract==case
    assert data["signed_down"] and data["signed_head"] and data["draft_tiles"]
    assert data["input_tokens"]>=248000
    assert data["min_reported_free_MiB"]>=640 and data["wddm_samples"]>0
    assert data["protected_per_layer"]==(16 if label==sessions["hot16"] else 96)
    checks=json.loads((folder/"checks.json").read_text(encoding="utf-8"))
    turns=data["turns"]
    frozen=root/("agent30-"+case+("-full" if case=="rollout" else "-count")+"-inputs")
    for f in frozen.iterdir():
        if f.is_file(): assert f.read_bytes()==(source/f.name).read_bytes(), f
    if case=="hot":
        prior=root/PRIOR
        first=len(list((root/(PRIOR+"-inputs")).glob("action-*.txt")))
        for k in range(6):
            assert (prior/f"answer-{k}.txt").read_bytes()==(source/f"action-{first+k}.txt").read_bytes()
        for i,check in enumerate(checks):
            verdict,message=feedback(i,(folder/f"answer-{i}.txt").read_text(encoding="utf-8"))
            assert verdict=={k:v for k,v in check.items() if k!="tool_ms"}
            if i<3: assert message==(source/f"turn-{i+1}.txt").read_text(encoding="utf-8")
    _,first_pass=evidence(case,checks,turns)
    long=[t for t in turns if t["visible"]>=256]
    stats=dict(label=label,source_files=data["source_files"],start=data["input_tokens"],end=turns[-1]["occupied"],
               output=data["all_visible"],prefill_s=data["prefill_s"],first_s=turns[0]["ttft_ms"]/1000,
               median_followup_s=data["followup_ttft_median_ms"]/1000,
               followup_total_s=sum(t["last_ms"] for t in turns[1:])/1000,
               generation=rate(turns),generation_256=rate(long) if long else None,
               long_replies=len(long),first_revised_pass=first_pass,
               expert_bytes=data["demand_expert_bytes"],kv_bytes=data["kv_fill_bytes"],misses=data["expert_misses"],
               capped=[t["turn"]+1 for t in turns if not t["eos"]],free=data["min_reported_free_MiB"],
               wall=data["wall_s"])
    opts=meta["args"][1:]
    opts[opts.index("--agent-session")+1]="session"
    opts[opts.index("--expert-keep")+1]="protected"
    return stats,meta["sha256"],opts

def compare_hot():
    reference=None
    for name in ("hot","hot16"):
        folder,meta=process(sessions[name])
        src=root/(sessions[name]+"-inputs")
        inputs={p.name:p.read_bytes() for p in src.iterdir() if p.is_file()}
        output=signatures(folder,("generated_ids ","agent_done=","cached=","widths_123468 ",
                                  "kv_misses=","relocate ","sweep_space="))
        runs=[dict(x.split("=") for x in line.split()) for line in signatures(folder,"run=")]
        work=[tuple(r[k] for k in ("seed","visible","eos","rounds","proposals","accepted","rollbacks","fallbacks"))
              for r in runs]
        assert len(work)==4
        sig=inputs,output,work,(folder/"out.txt").read_bytes()
        if reference is None: reference=sig
        assert reference==sig
    print("Matched prior and live history, settings except protection, outputs, schedule and KV demand.")

if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    subset="--tickets" in sys.argv
    labels=list(sessions.values())[:2 if subset else 4]
    subprocess.run([sys.executable,"tests/tickets30.py",*labels[:2]],check=True)
    records=[]
    hashes=set()
    opts={}
    for name,label in sessions.items():
        if label not in labels: continue
        stats,sha,cmd=inspect(label,"hot" if name=="hot16" else name)
        records.append(stats)
        hashes.add(sha)
        opts[name]=cmd
    assert len(hashes)==1 and opts["ledger"]==opts["rollout"]
    if not subset:
        assert opts["hot"]==opts["hot16"]
        compare_hot()
    tag="tickets" if subset else "workday"
    (root/f"v30-{tag}.json").write_text(json.dumps(records,indent=2)+"\n")
    subprocess.run([sys.executable,"tools/agent_dashboard.py","--output",f"agent30-{tag}.html",*labels],check=True)
    if "--gallery" in sys.argv and not subset:
        subprocess.run([sys.executable,"tools/agent_dashboard.py","--mixed","--output","agent30-tasks.html",
                        *labels,"agent30-six","agent28-retry-fenced","agent28-retry-live","agent28-transfers-live",
                        "agent26-cursor-live","agent24-preview","agent22-report-suite",
                        "agent22-release-suite","agent22-async-suite","agent22-invoices-suite","agent22-reopen"],check=True)
    print(json.dumps(records,indent=2))
