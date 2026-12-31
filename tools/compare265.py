"""Check the v264 forecast per turn before comparing any timing."""
import csv
import sys

from compare259 import fields, link, records
from parity235 import verify
from runs233 import counters, summarize
from storage226 import save

ORDER=["recall265-cache-a","base265-cache-a","base265-cache-b","recall265-cache-b"]


def forecast(recall):
    policy="input" if recall else "base"
    with open("benchmarks/v264-layers.csv") as f:
        rows=[r for r in csv.DictReader(f) if r["policy"]==policy]
    counts=[]
    for turn in range(4):
        layers=[r for r in rows if int(r["turn"])==turn]
        assert len(layers)==80 and sum(int(r["slots"]) for r in layers)==2*7783
        counts.append(sum(int(r["misses"]) for r in layers))
    assert sum(counts)==(15837 if recall else 16192)
    return [f"misses={n} link_bytes={2301952*n}" for n in counts]


def check(label):
    assert label in ORDER
    variant,case,_=label.split("-")
    recall=variant=="recall265"
    target=192000 if case=="cache" else 150000
    ref=f"split263-{case}-a"
    log=records(label)
    assert all(k in log for k in ("age_on_append=1","panel_gdn_q6=1","prompt_gdn_q6=1",
        "cold_gate=2","kv_protect_hits=1","panel_down=1",f"paged_prompt_tokens={target}",
        "overlap_cold_down=1",f"recall_input_heat={int(recall)} bytes={40960 if recall and case=='cache' else 0}"))
    keys=("widths_123468 ","expert_cache ","kv_misses=")
    assert [r for r in log if r.startswith(keys)]==[r for r in records(ref) if r.startswith(keys)]
    data=verify(label,ref,expected_fills=forecast(recall) if case=="cache" else None)
    data.update(recall=recall,misses=sum(int(r["misses"]) for r in fields(log,"bank_steps=")))
    return data


def write_sessions(cases):
    rows=[]
    for label in cases:
        for turn,item in enumerate(fields(records(label),"known_rows="),1):
            rows.append(dict(name=label,turn=turn,**item))
    assert len(rows)==12
    save("benchmarks/v265-input.csv",rows)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]:
        label=sys.argv[1]
        parity=check(label)
        r=summarize(label,[],[])
        c=counters(label)
        print(label,parity["visible"],"IDs matched",parity["misses"],"fills",r["prefill_s"],
              r["pooled_tps"],r["followup_tps"],r["wall_s"],c["min_sample_free_MiB"])
    else:
        parity=[check(name) for name in ORDER]
        assert len({r["sha256"] for r in parity})==1
        turns=[]
        starts=[summarize(name,[],turns) for name in ORDER]
        assert len({r["prompt"] for r in starts})==1 and all(r["checks"]==4 for r in starts)
        for suffix,rows in (("parity",parity),("starts",starts),("review",turns),
                            ("resources",[counters(name) for name in ORDER])):
            save(f"benchmarks/v265-{suffix}.csv",rows)
        save("benchmarks/v265-link.csv",[link(name) for name in ORDER])
        write_sessions(ORDER)
