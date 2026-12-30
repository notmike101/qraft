"""Evaluate prompt tiling on one executable with fixed panel verification."""
import sys
from parity235 import verify
from runs233 import ROOT, counters, summarize
from compare240 import export_pairs

ORDER = [
    "tile247-fixed-a",
    "base247-fixed-a",
    "base247-cache-a",
    "tile247-cache-a",
    "tile247-cache-b",
    "base247-cache-b",
    "base247-fixed-b",
    "tile247-fixed-b"
]


def check(label):
    assert label in ORDER
    variant,case,_=label.split("-")
    flag=int(variant=="tile247")
    log=(ROOT/label/"log.txt").read_text().splitlines()
    assert "panel_gdn_q6=1" in log and "cold_gate=2" in log
    assert [s for s in log if s.startswith("prompt_gdn_q6=")]==[f"prompt_gdn_q6={flag}"]
    reference=f"panel240-{case}-a"
    return verify(label,reference)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    if len(sys.argv)==2:
        label=sys.argv[1]
        print("matched visible",check(label)["visible"])
        r=summarize(label,[],[])
        print("prefill",r["prefill_s"],"pooled",r["pooled_tps"],"follow",r["followup_tps"],
              "free MiB",counters(label)["min_sample_free_MiB"])
    else:
        export_pairs(247,ORDER,check,"tile")
