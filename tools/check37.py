"""Audit residual normalization screening and matched target work."""
import json
from pathlib import Path
import sys

from compare16 import process, signatures
from compare18 import compare

ROOT = Path("results")
SAVED = ["v37-" + name for name in ("ref", "tile", "tile2", "ref2")]
LIVE = ["v4-v37-live-norm-" + letter for letter in "ab"]
CONTROL = ["v4-v33-live-reduce-" + letter for letter in "ab"]


def sweep():
    for name in ("a", "b"):
        path = ROOT / ("v37-" + name + ".txt")
        table = {}
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.startswith("width="):
                continue
            row = dict(cell.split("=") for cell in line.split())
            w, m = int(row["width"]), int(row["mode"])
            assert int(row["exact"]) == w * (2 * 8192 + 260)
            assert (w, m) not in table and float(row["median_us"]) > 0
            table[w, m] = float(row["median_us"])
        assert len(table) == 45
        for w in (2, 3, 4, 6, 8):
            times = [table[w, m] for m in range(9)]
            print("sweep", name, "width", w, "control us", times[0],
                  "mode 8 us", times[8], "time change %", round(100*(times[8]/times[0]-1), 3))


def blocks():
    profile, rollback = [(ROOT / ("v37-" + name + ".log")).read_text(encoding="utf-8-sig")
                         for name in ("profile", "rollback")]
    for width in (1, 2, 3, 4, 6, 8):
        assert f"exact width={width} logits=5959680" in profile
    assert "exact cases=29 state_bytes=66181120 divergent_logits=7201280" in rollback
    assert "verified forced loads=29966 plane comparisons=89898" in rollback
    print("Six widths, rollback and forced loads passed")


def matched(labels, active, agent=False):
    compare(labels, agent, ("--tile-norm",))
    previous = None
    hashes = set()
    for label in labels:
        root, meta = process(label)
        args = meta["args"][1:]
        on = label in active
        assert args.count("--tile-norm") == int(on)
        assert signatures(root, "tile_norm=") == (["tile_norm=1"] if on else [])
        assert not any(k in args for k in ("--profile", "--launch-clock", "--audit-experts", "--row-aging"))
        if on:
            args.remove("--tile-norm")
        if agent:
            args[args.index("--agent-session") + 1] = "session"
        elif "--fresh" in args:
            assert args == json.loads(Path("benchmarks/v33-args.json").read_bytes())
        else:
            assert args == process("v33-both")[1]["args"][1:]
        if label in active or label in SAVED:
            hashes.add(meta["sha256"])
        rows = [dict(k.split("=") for k in line.split()) for line in signatures(root, "run=")]
        keys = ("seed", "visible", "eos", "accepted", "proposals", "rollbacks", "fallbacks", "rounds")
        work = [tuple(row[key] for key in keys) for row in rows]
        state = signatures(root, ("widths_123468 ", "bank_steps=", "kv_misses=", "agent_done=",
                                  "expert_cache ", "relocate ", "sweep_space="))
        assert len(signatures(root, "widths_123468 ")) == len(rows)
        if previous is None:
            previous = args, work, state
        assert (args, work, state) == previous
    assert hashes == {process("v37-tile")[1]["sha256"]}
    print("Matched widths, inputs, acceptance, rollback, expert fills and KV requests")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    for arg in sys.argv[1:]:
        if arg == "sweep":
            sweep()
        elif arg == "blocks":
            blocks()
        elif arg == "saved":
            matched(SAVED, SAVED[1:3])
        elif arg == "fixed":
            matched(CONTROL + LIVE, LIVE)
        elif arg == "agent":
            matched(["agent33-reduce", "agent37-norm"], ["agent37-norm"], True)
        else:
            raise ValueError(arg)
