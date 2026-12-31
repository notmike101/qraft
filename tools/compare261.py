"""Match independent live verification against the v260 demand forecast."""
import csv
import sys

from compare240 import export_pairs
from compare259 import fields, link, records
from parity235 import verify
from runs233 import counters, summarize
from storage226 import save

ORDER=["hit261-cache-a","base261-cache-a","base261-cache-b","hit261-cache-b",
       "base261-fixed-a","hit261-fixed-a","hit261-fixed-b","base261-fixed-b"]


def check(label):
    assert label in ORDER
    variant,case,_=label.split("-")
    protect=variant=="hit261"
    target=192000 if case=="cache" else 150000
    ref=f"long259-{case}-a"
    log=records(label)
    assert all(key in log for key in ("age_on_append=1","panel_gdn_q6=1","prompt_gdn_q6=1",
              "cold_gate=2",f"kv_protect_hits={int(protect)}",f"paged_prompt_tokens={target}"))
    keys=("widths_123468 ","bank_steps=","expert_cache ")
    assert [r for r in log if r.startswith(keys)]==[r for r in records(ref) if r.startswith(keys)]
    suffix="-bound" if protect else ""
    with open(f"benchmarks/v260-{case}-{target}{suffix}.csv") as f:
        entries=[r for r in csv.DictReader(f) if r["protection"]==("bound64" if protect else "0")]
    kv=fields(log,"kv_misses=")
    assert len(kv)==(4 if case=="cache" else 6)
    for i,k in enumerate(kv):
        layers=[r for r in entries if int(r["turn"])==i]
        assert len(layers)==8 and {int(r["layer"]) for r in layers}==set(range(2,10))
        count=sum(int(r["misses"]) for r in layers)
        assert count==int(k["kv_misses"]) and count*8192==int(k["kv_link_bytes"]),(label,i,count,k)
    expected=[s.partition(" ")[2] for s in records(ref) if s.startswith("bank_steps=")]
    data=verify(label,ref,expected_fills=expected if protect else None,changed_pages=protect)
    data.update(pages=sum(int(k["kv_misses"]) for k in kv),protected=protect)
    return data


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    if sys.argv[1:]:
        label=sys.argv[1]
        parity=check(label)
        r=summarize(label,[],[])
        c=counters(label)
        print(label,parity["visible"],"IDs matched",parity["pages"],"page loads",r["prefill_s"],
              r["pooled_tps"],r["followup_tps"],r["wall_s"],c["min_sample_free_MiB"])
    else:
        export_pairs(261,ORDER,check,"hit")
        save("benchmarks/v261-link.csv",[link(name) for name in ORDER])
