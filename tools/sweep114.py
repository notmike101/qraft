"""Separate folded mixer time from the other Q8 projections in each sweep."""
from collections import Counter
import sys

from opening58 import B, read
from sweep108 import unprofiled
from trials114 import PAIRS


def trace():
    timeline = read(B/"v114-timeline.csv")
    mixers = read(B/"v114-mixer.csv")
    groups = {
        "attention": ("attention","index_2","select"),
        "experts": ("gate_panel","down","route_lists","single_down","single_gate","single_lists"),
        "step": ("prompt_taps","recurrence","gated"),
        "concurrent": ("concurrent_kernels",),
        "empty": ("no_kernel",),
    }
    totals = {}
    keys = ("span","mixer","other_q8",*groups,"other")
    print("Systems exclusive seconds, including any copy overlap. All terms after span partition it.")
    print("version start",*(f"{k:>10}" for k in keys))
    for version in (105,114):
        def display(start,values):
            print(version,f"{start:>6}",*(f"{values[k]/1e9:10.5f}" for k in keys))

        total = Counter()
        for span in read(B/f"v{version}-sweeps.csv"):
            token = span["start_token"]
            def parts(data):
                return {r["family"]:int(r["wall_ns"]) for r in data
                        if int(r["version"])==version and r["start_token"]==token}
            full,mix = parts(timeline),parts(mixers)
            assert sum(full.values())==sum(mix.values())==int(span["span_ns"])
            for k in ("concurrent_kernels","no_kernel"):
                assert full[k]==mix.pop(k)
            mix.pop("other")
            products = ("low","up") if version==105 else ("activated_down","combined_up")
            projection = sum(mix[k] for k in products)
            assert set(full)==set(sum(groups.values(),()))|{"q8","other"}
            row = Counter({k:sum(full[t] for t in terms) for k,terms in groups.items()})
            row["mixer"] = sum(mix.values())
            row["other_q8"] = full["q8"]-projection
            row["other"] = full["other"]-(row["mixer"]-projection)
            assert min(row.values())>=0 and sum(row.values())==int(span["span_ns"])
            row["span"] = int(span["span_ns"])
            total.update(row)
            display(token,row)
        display("total",total)
        totals[version] = total
    print("105 minus 114",*(f"{(totals[105][k]-totals[114][k])/1e9:10.5f}" for k in keys))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["trace"]):
        raise SystemExit("Enable assertions. Use trace for just the profiles.")
    trace()
    if len(sys.argv)==1:
        unprofiled(PAIRS)
