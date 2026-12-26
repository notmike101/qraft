"""Summarize prefill routing for independent Python source files.

Build input only from a fixed CPython stdlib allow-list. No benchmark
question, prefix fixture, model outputs, or captured routes are inputs.
"""
from pathlib import Path
import hashlib
import json
import os
import sys
import sysconfig

from bench import run


def main(label):
    stdlib = Path(sysconfig.get_path("stdlib"))
    parts = ["Read this collection of Python modules.\n"]
    hashes = {}
    for name in ["calendar", "textwrap", "heapq", "fractions", "bisect",
                 "statistics", "functools", "csv", "difflib", "enum"]:
        data = (stdlib / (name + ".py")).read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        parts.append("\n# " + name + ".py\n" + data.decode("utf-8")[:8500])
    parts.append("\nGive a short summary of the collection.")
    prompt = Path("results") / (label + "-prompt.txt")
    folder = Path("results") / label
    if folder.exists() or prompt.exists():
        raise FileExistsError(label)
    exe = Path("build") / (label + ".exe")
    os.environ["QWEN_EXE"] = str(exe)
    try:
        prompt.write_text("".join(parts), encoding="utf-8", newline="\n")
        opts = ["--ctx", "150512", "--chunk", "256", "--graph", "--reuse",
                "--stage", "--grouped", "--warp-select", "--argmax", "--gather",
                "--sample", "--seed", "16", "--file", str(prompt), "--tokens", "1",
                "--save-routing", str(folder / "routing.bin")]
        opts += Path("tools/joint150.args").read_text().split()
        run(label, opts)
        hashes["prompt"] = hashlib.sha256(prompt.read_bytes()).hexdigest()
        (folder / "source.json").write_text(json.dumps(hashes, indent=2))
    finally:
        prompt.unlink(missing_ok=True)


if __name__ == "__main__":
    main(sys.argv[1])
