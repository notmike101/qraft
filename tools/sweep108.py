"""Partition both saved Systems traces and locate each paired prefill delta."""
from collections import Counter
import sys

from opening58 import B, read


def trace():
    # Mutually exclusive kernel-family windows. Snapshot copies are accounted
    # for by the timeline in whatever window they overlap.
    groups = {
        "step": ("prompt_taps", "recurrence", "gated"),
        "q8": ("q8",),
        "experts": ("gate_panel", "down", "route_lists", "single_down", "single_gate", "single_lists"),
        "attention": ("attention", "index_2", "select"),
        "other": ("other", "no_kernel", "concurrent_kernels"),
    }
    timeline = read(B/"v108-timeline.csv")
    joined = read(B/"v108-joined.csv")
    print("Systems, seconds. Joined includes snapshot and gaps, reported separately.")
    print("version start   joined     total", *(f"{k:>9}" for k in groups))
    for version in ("105","108"):
        sums = Counter()
        def display(start, totals):
            print(version,f"{start:>9}",*(f"{totals[k]/1e9:9.5f}" for k in ("joined","span",*groups)))

        for sweep in read(B/f"v{version}-sweeps.csv"):
            start = sweep["start_token"]
            def match(row):
                return row["start_token"]==start and row["version"]==version
            parts = {r["family"]:int(r["wall_ns"]) for r in timeline if match(r)}
            assert set(parts)==set(sum(groups.values(),()))
            values = Counter({k:sum(parts[t] for t in tags) for k,tags in groups.items()})
            values["span"] = int(sweep["span_ns"])
            assert sum(values[k] for k in groups)==values["span"]
            steps = [int(r["joined_ns"]) for r in joined if match(r)]
            assert len(steps)==30*int(sweep["chunks"])
            values["joined"] = sum(steps)
            assert values["step"]<=values["joined"]<=values["span"]
            sums.update(values)
            display(start,values)
        display("total",sums)


def equal_work(control, candidate):
    """Difference of elapsed intervals ending at the same number of tokens."""
    for clock in (control,candidate):
        assert next(iter(clock.items()))==(0,0)
        assert list(clock)==sorted(clock)
        readings = list(clock.values())
        assert all(a<b for a,b in zip(readings,readings[1:]))
    assert next(reversed(control))==next(reversed(candidate))
    common = sorted(control.keys() & candidate.keys())
    deltas = {b:(control[b]-control[a])-(candidate[b]-candidate[a])
              for a,b in zip(common,common[1:])}
    assert abs(sum(deltas.values())-(control[common[-1]]-candidate[common[-1]]))<1e-8
    return deltas


def unprofiled(series):
    from request_pairs import starts
    chunks = read(B/f"v{series.version}-chunks.csv")
    runs = list(starts(series))
    assert len(runs)==8
    print("Unprofiled seconds saved by interval, labeled by common end position")
    for i in range(0,8,2):
        control,candidate = sorted(runs[i:i+2],key=lambda run:run[2])
        assert control[1]==candidate[1] and not control[2] and candidate[2]
        def windows(run):
            name,agent,_,rows = run
            end = float(rows[0]["prefill_ms"])/1000
            parts = [r for r in chunks if r["label"]==name]
            schedule = series.schedule if run[2] else series.control_schedule
            expected = schedule(agent).ends
            assert [int(r["pos"]) for r in parts]==expected
            # The log is rounded to milliseconds. Combine partial chunks
            # with prefill completion to avoid interpreting logging noise.
            # The review tail consists of 128 and 190 positions.
            full = parts[:-2] if agent else parts[:-1]
            assert int(full[-1]["pos"])==(192256 if agent else 149760)
            return {0:0, **{int(r["pos"]):float(r["time"]) for r in full}, expected[-1]:end}
        savings = equal_work(windows(control),windows(candidate))
        print(candidate[0],*(f"{pos}={delta:+.4f}" for pos,delta in savings.items()),
              "total",round(sum(savings.values()),4))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["trace"]):
        raise SystemExit("Enable assertions. Use trace to inspect only the profiles.")
    trace()
    if len(sys.argv)==1:
        from trials108 import PAIRS
        unprofiled(PAIRS)
