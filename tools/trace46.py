"""Recheck local Nsight Systems graph launches and journal transfer spans."""
import io
import json
import sqlite3
from contextlib import redirect_stdout
from pathlib import Path

from compare16 import process
from trace_groups import summarize


def capture(name, arm, state_bytes, kernel):
    p = Path("profiles") / name
    _, meta = process(arm)
    identity = json.loads(p.with_suffix(".hash").read_text(encoding="utf-8-sig"))
    assert identity["Hash"].lower() == meta["sha256"]
    args = json.loads(p.with_suffix(".args").read_text(encoding="utf-8-sig"))
    expected = meta["args"][1:]
    expected[expected.index("--width-ms")+1] = "1000,0,1000,0,1000,1"
    assert args == expected
    assert args[args.index("--vocab")+1] == "24576" and "--source-ranks" in args
    assert ("--rotate-state" in args) == (kernel == "bankDelta")
    with redirect_stdout(io.StringIO()):
        summarize(name)  # Checks the capture command and archived binary.
    db = sqlite3.connect(p.with_suffix(".sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    rows = list(db.execute("""SELECT s.value,k.gridX,k.gridY,k.end-k.start
                            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName"""))
    assert sum(n == "tiledGate" and y == 68 for n, x, y, t in rows) == 160
    assert sum(n == "tileHead" and x * 16 == 248320 for n, x, y, t in rows) == 4
    assert sum(n == "draftTile" and x * 16 == 24576 for n, x, y, t in rows) == 4
    assert sum(n == "candidates" and (x, y) == (485, 8) for n, x, y, t in rows) == 4
    delta = [t for n, x, y, t in rows if n == kernel and x == 1024]
    assert len(delta) == 180  # 30 layers x (four verifications + two replays)
    # Each of these launches has two same-size activity records. Time the
    # span, and count the one journalCopy() in each forward/replay graph.
    copies = list(db.execute("""SELECT correlationId,bytes,count(*),max(end)-min(start)
                              FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=8 AND bytes>1000000
                              GROUP BY correlationId,bytes"""))
    db.close()
    assert len(copies) == 6 and all(b == state_bytes and n == 2 for _, b, n, dt in copies)
    print(name, meta["sha256"], len(rows), "kernels")
    print(kernel, len(delta), "calls", sum(delta)/1e6, "ms")
    print(len(copies), "graph launches", state_bytes, "bytes each",
          sum(dt for _, _, _, dt in copies)/1e6, "ms across spans")
    return meta["sha256"]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    before = capture("v46-ref-trace", "v46-base", 66181120, "delta")
    after = capture("v46-rot-trace", "v46-rotate", 3266560, "bankDelta")
    assert before == after
