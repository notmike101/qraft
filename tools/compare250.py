"""Check expert aging against the v249 forecast and the v247 token stream."""
import csv
import sys
from parity235 import verify
from runs233 import ROOT, counters, summarize
from compare240 import export_pairs

ORDER = [
    "base250-cache-a",
    "fade250-cache-a",
    "fade250-cache-b",
    "base250-cache-b",
    "fade250-fixed-a",
    "base250-fixed-a",
    "base250-fixed-b",
    "fade250-fixed-b"
]


def forecast(enabled):
    with open("benchmarks/v249-appends.csv") as f:
        rows=[r for r in csv.DictReader(f) if float(r["scale"])==(.125 if enabled else 1.)]
    expected=[]
    for i in range(4):
        spans=[r for r in rows if int(r["turn"])==i]
        assert [r["stage"] for r in spans]==["input","verify"]
        misses=sum(int(r["misses"]) for r in spans)
        size=sum(int(r["bytes"]) for r in spans)
        assert size==misses*2301952
        expected.append(f"misses={misses} link_bytes={size}")
    return expected


def check(label):
    assert label in ORDER
    variant,case,_=label.split("-")
    enabled=variant=="fade250"
    reference=f"tile247-{case}-a"
    def widths(name):
        return [s for s in (ROOT/name/"log.txt").read_text().splitlines() if s.startswith("widths_123468 ")]
    log=(ROOT/label/"log.txt").read_text().splitlines()
    assert "panel_gdn_q6=1" in log and "cold_gate=2" in log and "prompt_gdn_q6=1" in log
    assert [s for s in log if s.startswith("age_on_append=")]==[f"age_on_append={int(enabled)}"]
    schedule=widths(label)
    assert schedule and schedule==widths(reference)
    if case=="cache":
        expected=forecast(enabled)
        if not enabled:
            verify(label,reference)
        return verify(label,reference,expected_fills=expected)
    return verify(label,reference)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    if len(sys.argv)==2:
        label=sys.argv[1]
        print("matched visible",check(label)["visible"])
        r=summarize(label,[],[])
        c=counters(label)
        print("prefill",r["prefill_s"],"pooled",r["pooled_tps"],"follow",r["followup_tps"],
              "misses",c["misses"],"free MiB",c["min_sample_free_MiB"])
    else:
        export_pairs(250,ORDER,check,"fade")
