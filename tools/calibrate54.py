"""Collect per-layer counts from independent coding tasks. Never execute the answers."""
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

TASKS = {
    "outline": (1451, """Build a Python library for reading Markdown outlines. Extract headings,
their levels and line numbers. Ignore apparent headings inside fenced code
blocks. Create stable slugs for repeated titles. Include tests for malformed
fences, non-ASCII titles and empty documents. Return Python source."""),
    "report": (1879, """Help me debug the report exporter in this project. It buffers all
rows before sending them to a CSV writer and treats numeric zero as missing.
Explain the failure, implement a streaming exporter that handles missing keys
and quoted text, and show regression tests and a short review of the change."""),
}


def inventory(path):
    raw = path.read_bytes()
    magic, version, rows, *counts = struct.unpack("<10243i", raw)
    assert (magic, version) == (0x52545134, 1) and rows > 0
    assert min(counts) >= 0 and max(counts) <= rows
    assert all(sum(counts[i:i+256]) == rows * 8 for i in range(0, len(counts), 256))
    return rows, sum(v > 0 for v in counts), hashlib.sha256(raw).hexdigest()


def prompt(task):
    project = ["Here are some utility modules from the current Python project.\n"]
    for i in range(96):
        project.append(f"""
# project/readers/source_{i}.py
def read_{i}(records, key="field{i}"):
    for index, item in enumerate(records):
        if key in item:
            yield index, str(item[key])
""")
    return "".join(project) + "\n" + TASKS[task][1] + "\n"


def collect(task, binary):
    from bench import run
    seed, _ = TASKS[task]
    name = "v54-cal-" + task
    folder = Path("results") / name
    path = Path("results") / (name + "-input.txt")
    if folder.exists() or path.exists():
        raise FileExistsError(name)
    path.write_bytes(prompt(task).encode())
    target = folder / "routing.bin"
    flags = Path("tools/scatter150.args").read_text().split()
    flags[flags.index("--cache-decay")+1] = "1"
    os.environ["QWEN_EXE"] = str(binary.resolve(strict=True))
    run(name, ["--ctx", "150512", "--chunk", "256", "--graph", "--reuse", "--stage",
               "--grouped", "--warp-select", "--argmax", "--gather", "--sample",
               "--seed", str(seed), "--anchor", "-1", "--file", str(path),
               "--runs", "16", "--tokens", "512", "--answer-counts", "--save-routing",
               str(target), *flags, "--dense-scatter", "--short-keys", "--paired-mix"])
    print(task, inventory(target))
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (path, folder/"out.txt", target)}
    (folder / "source.json").write_text(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3 or sys.argv[1] not in TASKS:
        raise SystemExit("usage: calibrate54.py outline|report path/to/qwen.exe")
    collect(sys.argv[1], Path(sys.argv[2]))
