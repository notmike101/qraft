"""Audit the 150K proposal vocabulary screen. Keep saved prefixes separate from fresh starts."""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

B = Path("benchmarks")
RANK = "benchmarks/python314.ids"
RANK_HASH = "c29bbc4994c34788b05d7246294e9e41b4346928a1414e8d3e6d07ce81665bf8"
FILE = B / "v45-saved.csv"
# Run names encode Ki rows except the 65,536-row controls.
ORDER = "ref code32 code16 code48 code64 base32 code32b ref2 rank24 control rank32 rank40 control2 rank24b".split()


def config(label):
    name = label.removeprefix("v45-")
    m = re.match(r"(rank|code|base)(\d+)", name)
    if m:
        return m[1], int(m[2]) * 1024
    assert name in ("ref", "ref2", "control", "control2")
    return "base", 65536


def validate_ranks():
    data = Path(RANK).read_text()
    assert hashlib.sha256(data.encode()).hexdigest() == RANK_HASH
    ids = [int(i) for i in data.split()]
    assert len(ids) == len(set(ids)) == 22727 and 0 <= min(ids) <= max(ids) < 248044


def validate(runs, agent=False):
    from compare16 import process, signatures
    from compare18 import compare

    compare(list(runs), agent, ("--source-ranks", RANK, "--code-vocab"),
            draft_rows={k: n for k, (_, n) in runs.items()})
    baseline = None
    for tag, (mode, n) in runs.items():
        folder, meta = process(tag)
        args = meta["args"][1:]
        assert args.count("--code-vocab") == int(mode != "base")
        assert args.count("--source-ranks") == int(mode == "rank")
        assert signatures(folder, "source_ranks=") == (["source_ranks=22727"] if mode == "rank" else [])
        assert signatures(folder, "code_rows=") == ([f"code_rows={n}"] if mode != "base" else [])
        diagnostic, = signatures(folder, "diagnostic=")
        assert diagnostic.endswith(f" vocab={n} target_vocab=248320")
        if mode == "rank":
            at = args.index("--source-ranks")
            assert args.pop(at + 1) == RANK
            args.pop(at)
        if mode != "base":
            args.remove("--code-vocab")
        args[args.index("--vocab") + 1] = "65536"
        if agent:
            args[args.index("--agent-session") + 1] = "history"
        if baseline is None:
            baseline = args
        assert baseline == args, tag


def export():
    from compare16 import process, signatures

    runs = {"v45-" + t: config(t) for t in ORDER}
    validate(runs)
    rows = []
    for label, (mode, n) in runs.items():
        folder, meta = process(label)
        table, = signatures(folder, "prompt_vocab=")
        placement, = signatures(folder, "expert_cache ")
        info, = signatures(folder, "diagnostic=")
        def field(line, key):
            return int(re.search(rf"\b{key}=(\d+)", line)[1])
        assert field(table, "prompt_vocab") == n
        assert len(signatures(folder, "cached=150000 evaluated=0")) == 6
        with (folder / "timings.csv").open() as f:
            for r, ids in zip(csv.DictReader(f), signatures(folder, "generated_ids "), strict=True):
                h = hashlib.sha256(" ".join(ids.split()[1:]).encode()).hexdigest()
                data = dict(label=label, mode=mode, rows=n, extra=field(table, "extra_rows"),
                            draft_bytes=field(info, "draft_bytes"), capacity=field(placement, "capacity"))
                for key in ("seed", "eos", "visible", "visible_ms", "rounds", "proposals", "accepted",
                            "rollbacks", "draft_ms", "verify_ms", "misses", "link_bytes", "kv_link_bytes", "free"):
                    data[key] = r[key]
                rows.append(dict(**data, output_ids_sha256=h, executable_sha256=meta["sha256"]))
    with FILE.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

CONTROL = ["v4-v44-live-split-" + x for x in "ab"]
LIVE = ["v4-v45-live-source-" + x for x in "ab"]
AGENT = ["agent44-cache-split", "agent45-cache-source"]


def live(agent):
    from compare16 import process, signatures
    runs = {}
    for tag in AGENT if agent else CONTROL + LIVE:
        mode = "rank" if "source" in tag else "base"
        runs[tag] = (mode, 24576) if mode == "rank" else (mode, 65536)
        if mode == "rank":
            root, meta = process(tag)
            assert meta["sha256"] == process("v45-rank24")[1]["sha256"]
            assert signatures(root, "cold_gate=") == ["cold_gate=2"]
    validate(runs, agent)
    if agent:
        # A changed shortlist can change the number of proposals, rounds,
        # misses and rollbacks. The task, history and final answer must match.
        root, _ = process(AGENT[1])
        old, _ = process(AGENT[0])
        report = json.loads((root / "agent.json").read_bytes())
        assert report["input_tokens"] == 192574 and report["source_files"] == 74
        assert report["source_ranks"] and report["code_vocab"] and report["draft_rows"] == 24576
        with (root / "turns.csv").open() as f, (old / "turns.csv").open() as g:
            for a, b in zip(csv.DictReader(f), csv.DictReader(g), strict=True):
                for key in "turn task passed input added cached occupied visible eos".split():
                    assert a[key] == b[key], key


def prefill(labels=None):
    """Write each actual segment. A smaller draft table can change the host layer count."""
    from compare16 import process, signatures

    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow("label host_layers chunk_capacity end_pos segment_tokens segment_s load_ms prefill_ms "
               "first_token_ms sweep_copies sweep_bytes".split())
    for label in labels or CONTROL + LIVE:
        folder, _ = process(label)
        def value(prefix, key):
            line, = signatures(folder, prefix)
            return dict(item.split("=", 1) for item in line.split() if "=" in item)[key]
        host = value("device_weights=", "host_layers")
        chunks = value("draft_shadow=", "sweep_chunks")
        load = value("diagnostic=fresh ", "load_ms")
        pre = value("prefill_ms=", "prefill_ms")
        copies = value("sweep_space=", "sweep_copies")
        payload = value("sweep_space=", "sweep_bytes")
        with (folder / "timings.csv").open() as f:
            first = next(csv.DictReader(f))["ttft_ms"]
        pos, elapsed = 0, 0.
        for line in signatures(folder, "prefill pos="):
            end, seconds = line.split()[1:3]
            end = int(end.split("=")[1])
            seconds = float(seconds.split("=")[1])
            assert 0 < end - pos <= int(chunks) * 256 and seconds > elapsed
            w.writerow([label, host, chunks, end, end - pos, round(seconds - elapsed, 3), load, pre, first,
                        copies, payload])
            pos, elapsed = end, seconds
        assert pos == 150000 and float(first) > float(pre) >= elapsed * 1000


def report():
    with (B / "coding150k.csv").open() as f:
        reference = {r["seed"]: (r["visible"], r["output_ids_sha256"])
                     for r in csv.DictReader(f) if r["build"] == "v4-slim" and r["start"] == "A"}
    assert len(reference) == 6
    with FILE.open() as f:
        samples = list(csv.DictReader(f))
    assert len(samples) == len(ORDER) * 6
    binaries = {}
    print("label rows slots rounds accepted draft_ms/round verify_ms/round requested_MB pooled low")
    for i, name in enumerate(ORDER):
        label = "v45-" + name
        rows = samples[6*i:6*i+6]
        mode, n = config(name)
        for j, r in enumerate(rows):
            assert r["label"] == label and r["mode"] == mode and int(r["rows"]) == n
            assert r["seed"] == str(16 + j) and r["eos"] == "1"
            assert (r["visible"], r["output_ids_sha256"]) == reference[r["seed"]]
            assert int(r["rounds"]) + int(r["accepted"]) == int(r["visible"])
            assert int(r["accepted"]) <= int(r["proposals"])
            assert int(r["free"]) >= 640 * 2**20 and float(r["visible_ms"]) > 0
            assert int(r["draft_bytes"]) == 888522496 + (n - 65536) * 4128
            assert binaries.setdefault(i >= 8, r["executable_sha256"]) == r["executable_sha256"]
        def total(k):
            return sum(int(r[k]) for r in rows)
        def phase(k):
            return sum(int(r["rounds"]) * float(r[k]) for r in rows) / total("rounds")
        assert total("visible") == 2131
        low = min(1000 * (int(r["visible"]) - 1) / float(r["visible_ms"]) for r in rows)
        pooled = 2125000 / sum(float(r["visible_ms"]) for r in rows)
        print(label, n, rows[0]["capacity"], total("rounds"), total("accepted"),
              round(phase("draft_ms"), 4), round(phase("verify_ms"), 4),
              round((total("link_bytes") + total("kv_link_bytes")) / 1e6, 1),
              round(pooled, 3), round(low, 3))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable Python assertions")
    validate_ranks()
    if sys.argv[1:] == ["--export"]:
        export()
    elif sys.argv[1:] in (["fixed"], ["agent"]):
        live(sys.argv[1] == "agent")
        sys.exit(0)
    elif sys.argv[1:] in (["fixed-widths"], ["sessions"]):
        from check39 import session_widths
        session_widths(LIVE + AGENT if sys.argv[1] == "sessions" else CONTROL + LIVE)
        sys.exit(0)
    elif sys.argv[1:] == ["prefill"]:
        prefill()
        sys.exit(0)
    elif sys.argv[1:]:
        raise SystemExit("run with --export only when all local logs are present")
    report()
