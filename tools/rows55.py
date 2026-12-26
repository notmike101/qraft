"""Compare independent DFlash2 orderings on the restored 150K prompt."""
import csv
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys

from check45 import B, RANK, validate_ranks
from compare16 import process, signatures
from compare18 import compare

ORDER = ("16 12 8 20 16-r8 12-r8 20-r8 24-r8 24 26 28 28b 26b 24b 24-symbols 28-spacing").split()
TABLE = B / "v55-rows.csv"
PATHS = {"source": RANK, **{s: "results/v55-" + s + ".ids" for s in ("top8", "symbols", "spacing")}}
MODEL = "C:/models/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
BASE = "v54-split"
EXE = "776a4f17dfd701bbe6b8ab534ac6b0b6fc0d30512f69bdb7a30ca2ae9cef5010"


def arm(tag):
    size, _, kind = tag.partition("-")
    return int(size.rstrip("b")) * 1024, ("top8" if kind == "r8" else kind or "source")


def coverage():
    source = Path(RANK).read_text().split()
    result = {}
    for kind, path in PATHS.items():
        ids = Path(path).read_text().split()
        if kind == "top8":
            assert ids == source[:8192]
        elif kind != "source":
            output = subprocess.check_output(["build/branches55/order55.exe", MODEL, RANK, kind], text=True)
            assert output.split() == ids
        lines = subprocess.check_output(["build/branches55/coverage55.exe", MODEL,
                                         "results/v4-v54-live-split-a/log.txt", path], text=True)
        for line in lines.splitlines():
            n, length, extra, *counts = map(int, line.split(","))
            assert length == len(ids) and len(counts) == 6
            result[n, kind] = (length, extra, counts)
    return result


def export():
    checks = coverage()
    variants = {"v55-code"+t: arm(t) for t in ORDER}
    paths = tuple(PATHS.values())
    compare([BASE, *variants], ignore=paths, draft_rows={BASE: 24576, **{n: a[0] for n, a in variants.items()}})
    expected = process(BASE)[1]["args"][1:]
    samples = []
    for tag, (n, kind) in variants.items():
        folder, meta = process(tag)
        opt = expected.copy()
        opt[opt.index("--vocab")+1] = str(n)
        opt[opt.index("--source-ranks")+1] = PATHS[kind]
        assert opt == meta["args"][1:] and meta["sha256"] == EXE
        length, extra, counts = checks[n, kind]
        assert signatures(folder, "source_ranks=") == [f"source_ranks={length}"]
        assert signatures(folder, "prompt_vocab=") == [f"prompt_vocab={n} extra_rows={extra}"]
        assert signatures(folder, "code_rows=") == [f"code_rows={n}"]
        line, = signatures(folder, "diagnostic=")
        assert line.endswith(f" vocab={n} target_vocab=248320")
        placement, = signatures(folder, "expert_cache ")
        slots = int(re.search(r"capacity=(\d+)", placement)[1])
        with (folder / "timings.csv").open() as f:
            for r, ids, absent in zip(csv.DictReader(f), signatures(folder, "generated_ids "), counts, strict=True):
                digest = sha256(" ".join(ids.split()[1:]).encode()).hexdigest()
                keep = "seed eos visible visible_ms rounds proposals accepted rollbacks draft_ms verify_ms misses link_bytes kv_link_bytes free"
                samples.append(dict(label=tag, rows=n, priority=kind, ranked=length, extra=extra, absent=absent,
                                    slots=slots, **{k:r[k] for k in keep.split()}, output_ids_sha256=digest, sha256=EXE))
    with TABLE.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(samples[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(samples)


def report():
    validate_ranks()
    with (B / "coding150k.csv").open() as f:
        reference = [r for r in csv.DictReader(f) if r["build"] == "v4-slim" and r["start"] == "A"]
    with TABLE.open() as f:
        samples = list(csv.DictReader(f))
    assert len(reference) == 6 and len(samples) == len(ORDER) * 6
    paired = {}
    print("arm slots absent rounds accepted draft_ms/round expert_MB kv_MB pooled_tps seed17")
    for i, t in enumerate(ORDER):
        part = samples[i*6:i*6+6]
        n, kind = arm(t)
        for r, ref in zip(part, reference, strict=True):
            assert r["label"] == "v55-code"+t and int(r["rows"]) == n and r["priority"] == kind
            assert r["sha256"] == EXE and 0 < int(r["extra"]) < n
            assert int(r["ranked"]) == dict(source=22727, top8=8192, symbols=24440, spacing=26469)[kind]
            assert all(r[k] == ref[k] for k in ("seed", "eos", "visible", "output_ids_sha256"))
            assert int(r["free"]) >= 640*2**20 and int(r["eos"]) == 1
            assert int(r["rounds"])+int(r["accepted"]) == int(r["visible"])
            assert 0 <= int(r["absent"]) < int(r["rounds"])
            ident = [v for k, v in r.items() if k not in ("label", "visible_ms", "draft_ms", "verify_ms", "free")]
            assert paired.setdefault((n, kind, r["seed"]), ident) == ident
        def total(key):
            return sum(int(r[key]) for r in part)
        draft = sum(float(r["draft_ms"])*int(r["rounds"]) for r in part) / total("rounds")
        print(t, part[0]["slots"], total("absent"), total("rounds"), total("accepted"), round(draft,4),
              round(total("link_bytes")/1e6,2), round(total("kv_link_bytes")/1e6,2),
              round(2125000/sum(float(r["visible_ms"]) for r in part),3),
              round(482000/float(part[1]["visible_ms"]),3))
    for n in (24576, 26624, 28672):
        sub = [r for r in samples if int(r["rows"]) == n and r["priority"] == "source"]
        assert len(sub) == 12
        print(n, "pooled", round(4250000 / sum(float(r["visible_ms"]) for r in sub), 4),
              "rounds by seed", [int(r["rounds"]) for r in sub[:6]])


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["export"]):
        raise SystemExit("use assertions with no arguments or export")
    if sys.argv[1:]:
        export()
    report()
