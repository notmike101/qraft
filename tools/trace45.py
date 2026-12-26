"""Check the traced executable, shapes and head timings in local Nsight Systems captures."""
from pathlib import Path
import json
import sqlite3
from compare16 import process
from trace_groups import summarize


def trace(label, arm, n):
    p = Path("profiles") / label
    identity = json.loads(p.with_suffix(".hash").read_text(encoding="utf-8-sig"))
    exe = Path(identity["Path"])
    _, meta = process(arm)
    assert identity["Hash"].lower() == meta["sha256"]
    args = json.loads(p.with_suffix(".args").read_text(encoding="utf-8-sig"))
    assert args[args.index("--vocab")+1] == str(n)
    assert args[args.index("--width-ms")+1] == "1000,0,1000,0,1000,1"
    assert ("--source-ranks" in args) == (arm == "v45-rank24")
    # The shared summarizer also checks the binary hash and capture command.
    from contextlib import redirect_stdout
    import io
    with redirect_stdout(io.StringIO()):
        summarize(label)
    db = sqlite3.connect(p.with_suffix(".sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    rows = list(db.execute("""SELECT s.value, k.gridX, k.gridY, k.gridZ, k.end-k.start
                           FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
                           ORDER BY k.start"""))
    names = ("prepare", "convolution", "delta", "pool")
    db.close()
    assert len(rows) > 4800
    assert sum(r[0] == "tiledGate" and r[2] == 68 for r in rows) == 160
    # The target grid still covers all 248,320 rows per position.
    assert sum(r[0] == "tileHead" and r[1] * 16 == 248320 for r in rows) == 4
    assert sum(r[0] == "candidates" and r[1:3] == (485, 8) for r in rows) == 4
    items = []
    for symbol in ("draftTile", "shortlist", "mergeRuns", "tiledGate", "panelDown"):
        calls = [r for r in rows if r[0] == symbol and (symbol != "draftTile" or r[1] == n//16)]
        assert len(calls) == (160 if symbol in ("tiledGate", "panelDown") else 4)
        if symbol == "shortlist":
            assert all(r[1:3] == (n//256, 7) for r in calls)
        items.append((symbol, len(calls), sorted({r[1:4] for r in calls}), sum(r[4] for r in calls)/1e6))
    print(exe.name, len(rows), "launches", "sha256", meta["sha256"])
    print(n, "draft rows, 248320 target rows, four width-eight rounds")
    print('projection or gate, calls, grids, summed ms')
    for row in items:
        print(*row)
    print('mixed-workload counts', *(f'{name}={sum(r[0] == name for r in rows)}' for name in names))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    trace("v45-base-trace", "v45-control", 32768)
    trace("v45-source-trace", "v45-rank24", 24576)
