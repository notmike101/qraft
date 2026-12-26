"""Audit six unprofiled histories under one exact engine configuration."""
from pathlib import Path
import json
from statistics import median
import sys
from compare16 import process,signatures
from agent_cases import followup

ROOT=Path("results")
# Label, frozen input source, previous completed reference
CASES={
    "report": ("agent22-report-suite","agent15-report-b","agent15-report-b"),
    "cache": ("agent22-pages","agent15-cache-b","agent21-pair"),
    "release": ("agent22-release-suite","agent18-release-count","agent18-release"),
    "async": ("agent22-async-suite","agent15-async-a","agent15-async-a"),
    "invoices": ("agent22-invoices-suite","agent20-invoices-count","agent20-invoices-long"),
    "reopen": ("agent22-reopen","agent22-reopen-count",None),
}


def rate(rows):
    return 1000*sum(t["visible"]-1 for t in rows)/sum(t["last_ms"]-t["ttft_ms"] for t in rows)


def audit(case,run):
    folder,meta=process(run)
    args=meta["args"][1:]
    pos=args.index("--agent-session")+1
    inputs=Path(args[pos])
    assert inputs==ROOT/(run+"-inputs")
    args[pos]="history"
    assert "--page-filter" in args and "--static-q8" in args
    data=json.loads((folder/"agent.json").read_text())
    assert data["input_tokens"]>=150000 and data["min_reported_free_MiB"]>=640 and data["wddm_samples"]>0
    assert (inputs/"case.txt").read_text()==case
    _,frozen,prior=CASES[case]
    original=ROOT/(frozen+"-inputs")
    files=["manifest.json","turn-0.txt"]+[p.name for pat in ("action-*.txt","result-*.txt") for p in original.glob(pat)]
    for f in files:
        assert (inputs/f).read_bytes()==(original/f).read_bytes(),(case,f)
    checks=json.loads((folder/"checks.json").read_text())
    assert len(checks)==len(data["turns"])==4
    for i,check in enumerate(checks):
        verdict,msg=followup(case,i,(folder/f"answer-{i}.txt").read_text(encoding="utf-8"),inputs)
        assert verdict=={k:v for k,v in check.items() if k!="tool_ms"},(case,i)
        if i<3:
            assert msg==(inputs/f"turn-{i+1}.txt").read_text(encoding="utf-8"),(case,i)
    if case=="reopen":
        for i in range(4):
            assert (inputs/f"action-{i+5}.txt").read_bytes()==(ROOT/"agent20-invoices-long"/f"answer-{i}.txt").read_bytes()
            if i<3:
                assert (inputs/f"result-{i+5}.txt").read_bytes()==(ROOT/"agent20-invoices-long-inputs"/f"turn-{i+1}.txt").read_bytes()
    exact=None
    if prior:
        ref=ROOT/prior
        exact=(signatures(ref,"generated_ids ")==signatures(folder,"generated_ids ") and
               (folder/"out.txt").read_bytes()==(ref/"out.txt").read_bytes() and
               all((inputs/f"turn-{i}.txt").read_bytes()==(ROOT/(prior+"-inputs")/f"turn-{i}.txt").read_bytes() for i in range(1,4)))
    ts=data["turns"]
    print(case,run,data["input_tokens"],ts[-1]["occupied"],data["all_visible"],
          "prefill",round(data["prefill_s"],3),"first",round(ts[0]["ttft_ms"]/1e3,3),
          "follow-up median",round(data["followup_ttft_median_ms"]/1e3,3),
          "three requests",round(sum(t["last_ms"] for t in ts[1:])/1e3,3),
          "generation",round(rate(ts),3),"wall",round(data["wall_s"],3),
          "free",data["min_reported_free_MiB"],"same IDs, bytes and feedback",exact)
    return (meta["sha256"],args),ts,exact


def collect(runs):
    identity=None
    turns=[]
    for case,run in runs.items():
        candidate,ts,_=audit(case,run)
        if identity is None: identity=candidate
        assert identity==candidate
        turns.extend(ts)
    print("Matched configuration",identity[0])
    followups=[t for t in turns if t["turn"]]
    for label,group in [("all",turns),("256+ tokens",[t for t in turns if t["visible"]>=256]),("follow-ups",followups)]:
        if group:
            print(label,len(group),"replies",sum(t["visible"] for t in group),"tokens",
                  round(rate(group),3),"visible tok/s",sum(not t["eos"] for t in group),"capped")
    for col in ("ttft_ms","last_ms","max_gap_ms"):
        series=[t[col] for t in followups]
        print("follow-ups",col,"median",median(series),"min",min(series),"max",max(series))
    print("follow-ups including input",1000*sum(t["visible"] for t in followups)/sum(t["last_ms"] for t in followups))


if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    collect({case:CASES[case][0] for case in sys.argv[1:] or CASES})
