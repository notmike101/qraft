"""Compare CPU submission costs with and without graph node tracing."""
import hashlib
import json
import sqlite3
from pathlib import Path
from statistics import mean, median, quantiles

from compare16 import process, signatures
from compare18 import compare


def clocks(lines):
    data = []
    for line in lines:
        if not line.startswith("launch_us "):
            continue
        fields = line.split()
        assert len(fields) == 12
        run, j, width = map(int, fields[1:4])
        counts = tuple(map(int, fields[4::2]))
        us = tuple(map(float, fields[5::2]))
        assert counts[:2] == (1, 1) and set(counts) <= {0, 1}
        assert all(t >= 0 and (c or not t) for c, t in zip(counts, us))
        data.append((run, j, width, counts, us))
    return data


def capture(rows):
    selected = [r for r in rows if r[0] == 0 and 12 <= r[1] <= 15]
    assert len(selected) == 4
    return [r[2] for r in selected], sum(sum(r[3]) for r in selected), sum(sum(r[4]) for r in selected)


def full(label):
    ref = "v33-both"
    compare([ref, label], False, ("--launch-clock",))
    root, meta = process(label)
    assert meta["args"][1:] == process(ref)[1]["args"][1:] + ["--launch-clock"]
    for key in ("widths_123468 ", "bank_steps=", "kv_misses="):
        assert signatures(root, key) == signatures(process(ref)[0], key)
    data = clocks(signatures(root, "launch_us "))
    assert len(data) == 545
    for run, line in enumerate(signatures(root, "run=")):
        fields = dict(v.split("=") for v in line.split())
        values = [v for v in data if v[0] == run]
        assert [v[1] for v in values] == list(range(int(fields["rounds"])))
        assert sum(v[2] - 1 for v in values) == int(fields["proposals"])
        assert sum(v[3][2] for v in values) == len(values) - 1
        assert sum(v[3][3] for v in values) == int(fields["rollbacks"])
    print("Host API microseconds, 65536 proposal rows, profiler off")
    print("kind calls mean median p95 max")
    for k, kind in enumerate(("target", "draft", "publish", "rollback")):
        ts = [v[4][k] for v in data if v[3][k]]
        print(kind, len(ts), *(round(x, 3) for x in
              (mean(ts), median(ts), quantiles(ts, n=20, method="inclusive")[18], max(ts))))
    print("mean total API us/round", round(mean(sum(v[4]) for v in data), 3))
    print("rounds 12-15", capture(data))
    return meta


def reduced(label, meta):
    for mode in ("off", "graph", "node"):
        base = Path("profiles") / (label + "-" + mode)
        args = json.loads(base.with_suffix(".args").read_bytes())
        expected = meta["args"][1:] + ["--runs", "1"]
        expected[expected.index("--vocab") + 1] = "32768"
        if mode != "off":
            expected.append("--profile")
        assert args == expected
        sha = json.loads(base.with_suffix(".hash").read_bytes())
        exe = Path(sha["Path"])
        assert hashlib.sha256(exe.read_bytes()).hexdigest() == sha["Hash"].lower() == meta["sha256"]
        if mode == "off":
            data = clocks(base.with_suffix(".log").read_text().splitlines())
            assert len(data) > 16
            widths, launches, elapsed = capture(data)
            print("32768 rows, rounds 12-15, widths", widths, "calls", launches)
        elif mode == "graph" and not base.with_suffix(".sqlite").exists():
            assert base.with_suffix(".qdstrm").stat().st_size > 0
            print("graph report unavailable, raw capture only")
            continue
        else:
            uri = base.with_suffix(".sqlite").resolve().as_uri() + "?mode=ro"
            with sqlite3.connect(uri, uri=True) as db:
                cmd, = db.execute("SELECT value FROM META_DATA_CAPTURE WHERE name='PROCESS_0:COMMAND'").fetchone()
                assert exe.name in cmd
                n, ns = db.execute("""SELECT COUNT(*), SUM(r.end-r.start)
                    FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id = r.nameId
                    WHERE s.value LIKE 'cudaGraphLaunch%'""").fetchone()
                assert n == launches
                if mode == "node":
                    rows = list(db.execute("""SELECT k.gridY FROM CUPTI_ACTIVITY_KIND_KERNEL k
                        JOIN StringIds s ON s.id=k.shortName WHERE s.value='tiledGate' ORDER BY k.start"""))
                    assert len(rows) == 160
                    assert [y for y, in rows] == [
                        (8*w + (w+1)//2 if w >= 4 else 9*w) for w in widths for _ in range(40)]
                elapsed = ns / 1000
        print(mode, "host API us", round(elapsed, 3))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    reduced("v36-clock", full("v36-clock"))
