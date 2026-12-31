"""Rerun independent histories without constraints. Never substitute constrained scores."""
import json
import sys

from compare259 import fields, records
from parity235 import verify
from qualification234 import heldout
from runs233 import ROOT, counters, save

SHA="5f0f3a1457fe3bf26cc9e72720ad23bba7ecc5b707f6e7c80b8c9b4f7ae0654f"


def check(case):
    assert case in ("mail","batch")
    name=f"q263-{case}-a"
    base=f"long259-{case}-a"
    trace=f"trace261-{case}-192000"
    log=records(name)
    assert all(k in log for k in ("kv_protect_hits=1","overlap_cold_down=1","cold_gate=2",
        "panel_down=1","age_on_append=1","panel_gdn_q6=1","prompt_gdn_q6=1","paged_prompt_tokens=192000"))
    count=("widths_123468 ","bank_steps=","kv_misses=","expert_cache ","cached=","agent_done=","generated_ids ")
    assert [s for s in log if s.startswith(count)]==[s for s in records(trace) if s.startswith(count)]
    fills=[s.partition(" ")[2] for s in records(base) if s.startswith("bank_steps=")]
    parity=verify(name,base,expected_fills=fills,changed_pages=True)
    assert parity["sha256"]==SHA
    for t in range(4):
        answer=f"answer-{t}.txt"
        assert (ROOT/name/answer).read_bytes()==(ROOT/base/answer).read_bytes()
    def tasks(label):
        return [(r["task"],r["passed"]) for r in json.loads((ROOT/label/"checks.json").read_text())]
    assert tasks(name)==tasks(base)
    assert sum(ok for _,ok in tasks(name))==3
    turns=list(heldout(case,263,SHA))
    assert len(turns)==8
    sample=counters(name)
    parity.update(pages=sum(int(r["kv_misses"]) for r in fields(log,"kv_misses=")),passed=sum(ok for _,ok in tasks(name)))
    print(name,parity["visible"],"IDs matched",parity["passed"],"/4",sample["min_sample_free_MiB"],"MiB")
    return parity,sample,turns


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]:
        check(sys.argv[1])
    else:
        data,samples,turns=zip(*(check(case) for case in ("mail","batch")))
        save("benchmarks/v263-heldout-parity.csv",data)
        save("benchmarks/v263-heldout-resources.csv",samples)
        save("benchmarks/v263-heldout.csv",[t for series in turns for t in series])
