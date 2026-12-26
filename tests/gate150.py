"""Qualify a fresh measured cell against the frozen control and speed floor."""
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

from check150 import get


def main(name):
    root = Path("results")
    folder = root / name
    ref = root / "v2-control"
    meta = json.loads((folder / "identity.json").read_text())
    args = meta["args"]
    assert meta["code"] == 0 and "--bench-load" not in args
    assert hashlib.sha256(Path(args[0]).read_bytes()).hexdigest() == meta["sha256"]
    assert "--sample" in args and "--streams" not in args and "--mtp" not in args
    for flag, expected in (("--ctx", "150512"), ("--occupied", "150000"),
                           ("--tokens", "512"), ("--anchor", "-1"),
                           ("--runs", "6"), ("--seed", "16")):
        assert args.count(flag) == 1 and args[args.index(flag) + 1] == expected, flag
    original = json.loads((ref / "identity.json").read_text())
    assert original["sha256"] == "46110bacf4fb35362e697908040802ac82c9923de3aa7102922b450f07784056"
    prefix, responses, before = get(ref.name)
    prompt, actual, rows = get(name)
    assert prefix == prompt and len(prompt.split()) == 150001 and responses == actual
    assert (folder / "out.txt").read_bytes() == (ref / "out.txt").read_bytes()
    assert len(rows) == 6 and sum(int(r["visible"]) for r in rows) == 2131
    for i, row in enumerate(rows):
        assert row["eos"] == "1" and int(row["seed"]) == 16 + i
        assert int(row["evaluated"]) == (0 if i else 150000)
        assert int(row["cached"]) == (150000 if i else 0)
        assert 1 < int(row["visible"]) <= 512
    with (folder / "wddm.csv").open() as f:
        samples = list(csv.DictReader(f))
    assert samples and max(int(v["dedicated"]) for v in samples) > 0
    def warm(requests):
        return [float(r["gen_tps"]) for r in requests[1:]]
    speeds = warm(rows)
    first = float(rows[0]["gen_tps"])
    gaps = [list(map(float, x.split()[1:])) for x in (folder / "log.txt").read_text().splitlines()
            if x.startswith("visible_ms ")]
    assert len(gaps) == len(rows)
    # Enforce the floor on the recorded intervals, before rounding to three decimals.
    for g,row in zip(gaps,rows):
        assert len(g)==int(row["visible"]) and all(b>a for a,b in zip(g,g[1:]))
    raw=[1000*(len(g)-1)/(g[-1]-g[0]) for g in gaps]
    assert all(abs(x-y)<.001 for x,y in zip(raw,[first]+speeds))
    first,speeds=raw[0],raw[1:]
    pooled = 1000 * sum(len(g) - 1 for g in gaps[1:]) / sum(g[-1] - g[0] for g in gaps[1:])
    median = statistics.median(speeds)
    print("same prompt, seeds, 2131 IDs, bytes, EOS and 512 output reserve verified")
    print("prefill speedup %.3fx" % (float(before[0]["prefill_ms"]) / float(rows[0]["prefill_ms"])))
    print("visible generation median speedup %.3fx" % (median / statistics.median(warm(before))))
    print("pooled warm first-to-last rate %.3f tok/s" % pooled)
    print("warm median duration %.4f ms/step, required %.4f ms/step" % (1000 / median, 1000 / 150))
    print("first %.3f, warm median %.3f, warm minimum %.3f, warm maximum %.3f" %
          (first, median, min(speeds), max(speeds)))
    print("runs reaching 150 tok/s", sum(x >= 150 for x in speeds + [first]), "of 6")
    if min(speeds + [first]) < 150:
        print("150 tok/s floor unmet")
        return 2
    print("150 tok/s floor met on all six streamed answers")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))