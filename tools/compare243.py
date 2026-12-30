"""Q5_K_M cold-gate schedule, changing one verifier option only."""
import sys
from parity235 import verify
from profile238 import PANEL
from runs233 import ROOT, save, report, summarize, counters

ORDER = [
    "fused243-cache-a",
    "separate243-cache-a",
    "separate243-cache-b",
    "fused243-cache-b"
]


def check(label):
    assert label in ORDER
    fused=label.startswith("fused")
    log=(ROOT/label/"log.txt").read_text().splitlines()
    assert "panel_gdn_q6=1" in log and f"cold_gate={1 if fused else 2}" in log
    row=verify(label,"panel240-cache-a",fused_gate=fused)
    assert row["sha256"]==PANEL
    r=summarize(label,[],[])
    assert r["checks"]==4 and row["visible"]==5308
    print(label, "panel parity",row["visible"],"min free",counters(label)["min_sample_free_MiB"])
    return row


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    if len(sys.argv)==2:
        check(sys.argv[1])
    else:
        rows=[check(k) for k in ORDER]
        save("benchmarks/v243-parity.csv",rows)
        report("benchmarks/v243",ORDER)
