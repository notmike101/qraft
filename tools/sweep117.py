"""Charge the FFN mixer once, leaving the rest of each sweep visible."""
from collections import Counter
import sys

from opening58 import B, read
from sweep108 import unprofiled
from trials117 import PAIRS


def trace():
    timeline = read(B/"v117-timeline.csv")
    groups = {
        "attention": ("attention","index_2","select"),
        "experts": ("gate_panel","down","route_lists","single_down","single_gate","single_lists"),
        "step": ("prompt_taps","recurrence","gated"),
        "concurrent": ("concurrent_kernels",),
        "empty": ("no_kernel",),
    }
    keys = ("span","front","products","other_q8",*groups,"other")
    print("Exclusive seconds, including any concurrent copies. Front + products = FFN mixer.")
    print("version start",*(f"{k:>10}" for k in keys))

    def display(label,row):
        print(label,*(f"{row[k]/1e9:10.5f}" for k in keys))

    totals = {}
    for version,table in ((114,116),(117,117)):
        windows = read(B/f"v{table}-windows.csv")
        total = Counter()
        for sweep in read(B/f"v{version}-sweeps.csv"):
            start = sweep["start_token"]
            parts = {r["family"]:int(r["wall_ns"]) for r in timeline
                     if int(r["version"])==version and r["start_token"]==start}
            assert set(parts)==set(sum(groups.values(),()))|{"q8","other"}
            row = Counter({k:sum(parts[t] for t in terms) for k,terms in groups.items()})
            for r in windows:
                if r["start_token"]==start:
                    projection = r["stage"] in ("downActivated","upCombined")
                    ns = int(r["exclusive_ns"])
                    row["products" if projection else "front"] += ns
                    parts["q8" if projection else "other"] -= ns
            row["other_q8"],row["other"] = parts["q8"],parts["other"]
            assert min(row.values())>=0 and sum(row.values())==int(sweep["span_ns"])
            row["span"] = int(sweep["span_ns"])
            assert set(row)==set(keys)
            display(f"{version} {start:>9}",row)
            total.update(row)
        display(f"{version}     total",total)
        totals[version] = total
    display("114 minus 117",{k:totals[114][k]-totals[117][k] for k in keys})


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["trace"]):
        raise SystemExit("Enable assertions. Use trace for just the profiles.")
    trace()
    if len(sys.argv)==1:
        unprofiled(PAIRS)
