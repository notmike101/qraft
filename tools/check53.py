"""Check equivalent work for specialized short gates and vector loads."""
import csv
from contextlib import redirect_stdout
import sys
from check51 import B, validate_runs
from check50 import export_saved, report_saved

ARMS = ("base", "short")
SHORT = ["v53-base", "v53-short", "v53-short2", "v53-base2"]
SAVED = ["v53-plain", "v53-both", "v53-both2", "v53-plain2"]
BASE = ["v4-v52-live-prime-" + s for s in "ab"]
LIVE = ["v4-v53-live-both-" + s for s in "ab"]
AGENT = ["agent52-cache-prime", "agent53-cache-both"]
CSV = B / "v53-saved.csv"


def validate(labels, agent=False):
    validate_runs(labels, agent, SAVED, LIVE, AGENT, 53)


def breakdown(rebuild):
    from check39 import session_widths
    path = B / "v53-restored-widths.csv"
    if rebuild:
        with path.open("w", newline="") as out, redirect_stdout(out):
            session_widths(SHORT + SAVED)
    with path.open() as f:
        data = list(csv.DictReader(f))
    assert len(data) == 48
    assert {r["label"] for r in data} == set(SHORT + SAVED)
    for names in (SHORT, SAVED):
        print("Control / variant", names[0], names[1], "mean verification ms over six replies")
        for widths in ((1, 2, 3), (4, 6, 8)):
            times = []
            for label in names:
                part = [r for r in data if r["label"] == label and int(r["width"]) in widths]
                assert [int(r["width"]) for r in part] == list(widths)
                assert sum(int(r["rounds"]) for r in part) == (219 if widths[0] == 1 else 299)
                times.append(sum(float(r["verify_ms"]) for r in part))
            old = (times[0]+times[-1])/2
            new = (times[1]+times[2])/2
            print(widths, round(old, 3), round(new, 3), "saved", round(old-new, 3),
                  "paired savings", round(times[0]-times[1], 3), round(times[3]-times[2], 3))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    task = sys.argv[1:]
    if task in ([], ["saved"], ["short"]):
        if task == ["short"]:
            validate_runs(["v52-prime-early", "v53-short-check", *SHORT], False, SHORT, LIVE, AGENT, 53)
            export_saved(CSV, SHORT)
        report_saved(CSV, SHORT, ARMS, "v52")
        if task != ["short"]:
            path = B / "v53-combined.csv"
            if task:
                validate(["v52-prime-early", "v53-both-check", *SAVED])
                export_saved(path, SAVED)
            report_saved(path, SAVED, ["plain", "both"], "v52")
            breakdown(bool(task))
    elif task == ["fixed"]:
        validate(BASE + LIVE)
    elif task == ["agent"]:
        validate(AGENT, True)
    elif task == ["pacing"]:
        from pacing47 import export
        validate(BASE + LIVE)
        validate(AGENT, True)
        export(LIVE + AGENT[1:], B / "v53-pacing.csv")
    elif task == ["prefill"]:
        from check45 import prefill
        prefill(BASE + LIVE)
    elif task in (["fixed-widths"], ["sessions"]):
        from check39 import session_widths
        session_widths(BASE + LIVE if task == ["fixed-widths"] else LIVE + AGENT)
    else:
        raise SystemExit("unknown audit")
