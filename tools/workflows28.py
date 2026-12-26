"""Replay recorded tool interactions and rebuild the local long-context dashboard."""
from pathlib import Path
import json
import subprocess
import sys

from agent_dashboard import evidence
from agent_report import summary

if __name__=="__main__":
    if not __debug__: raise RuntimeError("use assertions")
    root=Path("results")
    retry=["agent28-retry-fenced","agent28-retry-live"]
    sql="agent28-transfers-live"
    subprocess.run([sys.executable,"tests/retry_case.py",*retry],check=True)
    subprocess.run([sys.executable,"tests/transfers_case.py",sql],check=True)
    rows=[]
    labels=[*retry,sql]
    for name in labels:
        record=summary(name,persist=False)
        checks=json.loads((root/name/"checks.json").read_text(encoding="utf-8"))
        source=root/(name+"-inputs")
        case=(source/"case.txt").read_text()
        turns=record["turns"]
        _,first=evidence(case,checks,turns)
        longer=[t for t in turns if t["visible"]>=256]
        assert longer
        stats=dict(name=name,source_files=record["source_files"],start=record["input_tokens"],
                   end=turns[-1]["occupied"],output=record["all_visible"],first_s=turns[0]["ttft_ms"]/1000,
                   median_followup_s=record["followup_ttft_median_ms"]/1000,
                   followup_total_s=sum(t["last_ms"] for t in turns[1:])/1000,
                   pooled=record["pooled_visible_tps"],
                   pooled_256=1000*sum(t["visible"]-1 for t in longer)/sum(t["last_ms"]-t["ttft_ms"] for t in longer),
                   long_replies=len(longer),first_full_pass=first,
                   complete=all(t["eos"] for t in turns),min_free=record["min_reported_free_MiB"])
        rows.append(stats)
    print(json.dumps(rows,indent=2))
    (root/"v28-workflows.json").write_text(json.dumps(rows,indent=2)+"\n")
    if "--gallery" in sys.argv:
        subprocess.run([sys.executable,"tools/agent_dashboard.py","--mixed","--output","agent28-tasks.html",
                        *labels,"agent28-bias","agent26-cursor-live","agent24-preview","agent22-report-suite",
                        "agent22-release-suite","agent22-async-suite","agent22-invoices-suite","agent22-reopen"],check=True)
