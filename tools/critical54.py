"""Check FIFO capacity and attention dependencies in integrated Nsight Systems captures."""
import csv
from pathlib import Path
import sqlite3
import sys

from check54 import B, FLAT, SPLIT
from trace49 import capture

WIDTHS = (3, 8, 4, 1)
OUT = B / "v54-fill.csv"


def extract(arm, plan):
    name = "v54-" + arm
    tag = name + "-nsys"
    sha = capture(tag, name)[0][-1]
    url = Path("profiles", tag+".sqlite").resolve().as_uri() + "?mode=ro"
    db = sqlite3.connect(url, uri=True)
    try:
        data = list(db.execute("""SELECT s.value,k.start,k.end,k.graphId,k.gridY,t.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
            JOIN StringIds t ON t.id=k.demangledName ORDER BY k.start"""))
    finally:
        db.close()
    rounds = [(k[4], k[3]) for k in data if k[0] == "candidates"]
    assert tuple(w for w, _ in rounds) == WIDTHS and len(set(g for _, g in rounds)) == 4
    for width, graph in rounds:
        kernels = [k for k in data if k[3] == graph]
        resolves = [k for k in kernels if k[0] in ("resolveBlock", "resolve")]
        fills = [k for k in kernels if k[0] == "fill"]
        ropes = [k for k in kernels if k[0] == "rope"]
        reads = [k for k in kernels if k[0] == "attendTile"]
        assert len(resolves) == len(fills) == 8 and len(ropes) == len(reads) == 10
        for i, pages in enumerate(plan, 2):
            resolve, fill, rope, read = resolves[i-2], fills[i-2], ropes[i], reads[i]
            assert f"kvfifo::{resolve[0]}<(int){pages}>" in resolve[5], resolve[5]
            assert resolve[0] == ("resolve" if width == 1 else "resolveBlock")
            assert reads[i-1][2] < resolve[1] < fill[1] < read[1]
            # Device timestamps can differ by a few tens of nanoseconds
            # across streams at a dependency boundary.
            assert max(fill[2], rope[2]) <= read[1]+500
            yield dict(arm=arm, width=width, attention_layer=i, pages=pages, resolve_ns=resolve[2]-resolve[1],
                       fill_ns=fill[2]-fill[1], resolve_to_attention_ns=read[1]-resolve[1],
                       fill_after_rope_ns=max(0, fill[2]-max(fill[1], rope[2])), sha256=sha)


def report():
    with OUT.open() as f:
        data = list(csv.DictReader(f))
    with (B / "v54-saved.csv").open() as f:
        assert {r["executable_sha256"] for r in csv.DictReader(f)} == {r["sha256"] for r in data}
    assert len(data) == 64 and len({r["sha256"] for r in data}) == 1
    for arm, plan in (("flat", FLAT), ("split", SPLIT)):
        part = [r for r in data if r["arm"] == arm]
        assert [(int(r["width"]), int(r["attention_layer"]), int(r["pages"])) for r in part] == [
            (w,i,n) for w in WIDTHS for i,n in enumerate(plan,2)]
        print(arm, "resolve, fill, resolve to attention, fill after RoPE in ms")
        for name in (*WIDTHS, "all", "layer 2"):
            rows = [r for r in part if name == "all" or name == int(r["width"])
                    or (name == "layer 2" and r["attention_layer"] == "2")]
            for r in rows:
                assert int(r["fill_ns"]) > 0 and int(r["resolve_ns"]) > 0
                assert 0 <= int(r["fill_after_rope_ns"]) <= int(r["fill_ns"])
            print(name, *[round(sum(int(r[k]) for r in rows)/1e6, 4) for k in rows[0] if k.endswith("_ns")])


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["export"]):
        raise SystemExit("use assertions and no arguments or export")
    if sys.argv[1:]:
        rows = [*extract("flat", FLAT), *extract("split", SPLIT)]
        with OUT.open("w", newline="") as f:
            out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
    report()
