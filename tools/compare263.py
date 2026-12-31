"""Check every independent Q5_K_M run against the hit-protected v261 control."""
import sys
from compare240 import export_pairs
from compare259 import fields, link, records
from parity235 import verify
from runs233 import counters, summarize
from storage226 import save

ORDER=["split263-fixed-a","base263-fixed-a","base263-fixed-b","split263-fixed-b",
       "base263-cache-a","split263-cache-a","split263-cache-b","base263-cache-b"]


def check(label):
    assert label in ORDER
    variant,case,_=label.split("-")
    split=variant=="split263"
    target=192000 if case=="cache" else 150000
    ref=f"hit261-{case}-a"
    log=records(label)
    assert all(key in log for key in ("age_on_append=1","panel_gdn_q6=1","prompt_gdn_q6=1",
              "cold_gate=2","kv_protect_hits=1","panel_down=1",f"paged_prompt_tokens={target}",
              f"overlap_cold_down={int(split)}"))
    keys=("widths_123468 ","bank_steps=","expert_cache ","kv_misses=")
    assert [r for r in log if r.startswith(keys)]==[r for r in records(ref) if r.startswith(keys)]
    data=verify(label,ref)
    data.update(pages=sum(int(k["kv_misses"]) for k in fields(log,"kv_misses=")),split=split)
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
        export_pairs(263,ORDER,check,"split")
        save("benchmarks/v263-link.csv",[link(name) for name in ORDER])
