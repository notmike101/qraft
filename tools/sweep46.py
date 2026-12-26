"""Reconstruct the storage and weight-copy schedule from recorded prefill segments."""
import csv
from pathlib import Path
import sys

from check46 import AGENT, B, LIVE

FILE = B / "v46-sweeps.csv"


def export(labels):
    from compare16 import process, signatures
    rows = []
    for label in labels:
        folder, _ = process(label)
        def field(prefix, key):
            s, = signatures(folder, prefix)
            return int(dict(i.split("=") for i in s.split() if "=" in i)[key])
        fixed = label in LIVE
        prefix = 150000 if fixed else field("agent_tokens=", "agent_tokens")
        cap = 150512 if fixed else field("agent_tokens=", "cap")
        host = field("device_weights=", "host_layers")
        copies = field("sweep_space=", "sweep_copies")
        size = field("sweep_space=", "sweep_bytes")
        ends = [int(s.split()[1].split("=")[1]) for s in signatures(folder, "prefill pos=")]
        assert ends[-1] == prefix
        for j, line in enumerate(signatures(folder, "future_sweep ")):
            plan = dict(i.split("=") for i in line.split()[1:])
            rows.append(dict(label=label, prefix=prefix, capacity=cap, host_layers=host, **plan,
                             end=ends[j], process_copies=copies, process_bytes=size))
    with FILE.open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def check():
    with FILE.open() as f:
        data = list(csv.DictReader(f))
    labels = list(dict.fromkeys(r["label"] for r in data))
    assert labels in (LIVE, LIVE + [AGENT[1]])
    for label in labels:
        rows = [{k: int(v) for k, v in r.items() if k != "label"} for r in data if r["label"] == label]
        pos = 0
        for r in rows:
            cap, host = r["capacity"], r["host_layers"]
            assert (cap, host, r["prefix"]) == ((150512, 10, 150000) if label in LIVE else (200960, 13, 192574))
            assert r["pos"] == pos and r["chunks"] <= 269 and r["permanent"] == 93
            assert r["borrowed"] == max(0, r["chunks"]-r["permanent"])
            first = r["first_cache"]
            assert first == (host+1)//4
            free = {i: pos + 256*r["borrowed"] for i in range(first, 10)}
            for j in range(r["borrowed"]):
                layer = first + j % (10-first)
                assert 4*layer+3 >= host+1 and pos + (j+1)*256 <= free[layer]
                free[layer] += 4096
                assert free[layer] <= cap
            pos += r["chunks"]*256
            assert pos == r["end"]
            assert r["process_copies"] == len(rows)*(host + 2)
            assert r["process_bytes"] == r["process_copies"]*486539264
        tail = rows[0]["prefix"] - pos
        assert tail == (240 if label in LIVE else 318)
        print(label, "chunks", [r["chunks"] for r in rows], "remaining tokens", tail,
              "copies", rows[0]["process_copies"], "total bytes", rows[0]["process_bytes"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1:] == ["--fixed"]:
        export(LIVE)
    elif sys.argv[1:] == ["--all"]:
        export(LIVE + [AGENT[1]])
    elif sys.argv[1:]:
        raise SystemExit("run without arguments to check the published data")
    check()
