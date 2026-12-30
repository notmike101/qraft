"""Summarize trace-free v201 pairs independently of the route diagnostics."""
from statistics import mean
from live201 import ARMS, STAGES, B, check, label, read


def paired(results):
    for arm in ARMS:
        a,b = (results[label(arm,stage)] for stage in ("a","b"))
        avg = {k:mean((a[k],b[k])) for k in a}
        avg["rate"] = 4511/avg["stream"]
        avg["follow_rate"] = 2979/avg["follow"]
        avg["min_free"] = min(a["min_free"],b["min_free"])
        avg["worst"] = min(a["worst"],b["worst"])
        yield arm,avg


def comparisons(results):
    for stage in ("a","b"):
        for ref in ("control","row_once"):
            a,b = [results[label(p,stage)] for p in (ref,"blend")]
            print(stage,ref,"minus blend",
                  *(f"{k}={a[k]-b[k]:+.4f}" for k in
                    ("prefill","stream","follow","wait","verify","known","wall")))


def report():
    if not __debug__:
        raise SystemExit("Use assertions.")
    results = check(STAGES)
    assert len(results)==9
    print("Clean measurements only. Times in seconds except tokenization, waits, known input, draft and verify in ms.")
    for arm,data in paired(results):
        print(arm,*(f"{k}={v:.4f}" for k,v in data.items()))
    comparisons(results)
    for phase in ("prefill","first_reply"):
        clocks = [r for r in read(B/"v201-clock-summary.csv")
                  if r["phase"]==phase and not r["label"].endswith("-audit")]
        hw = [r for r in read(B/"v201-hardware.csv")
              if r["phase"]==phase and not r["label"].endswith("-audit")]
        assert len(clocks)==len(hw)==6 and all(a["label"]==b["label"] for a,b in zip(clocks,hw))
        print(phase,"software thermal samples",sum(int(r["sw_thermal"]) for r in clocks),
              "of",sum(int(r["samples"]) for r in clocks))
        for r,c in zip(hw,clocks):
            print(r["label"],r["link"],"MHz",r["sm_mhz"],"busy",r["gpu_pct"],
                  "thermal",c["sw_thermal"],"of",c["samples"],"RX/TX KiB/s",r["rx_kibs"],r["tx_kibs"])


if __name__=="__main__":
    report()
