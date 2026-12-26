"""Collect an independent placement histogram on general Python answers.

This program neither reads the performance fixture nor executes generated code.
Use a separate CLI invocation for the prefill census.
"""
import hashlib
import json
import os
from pathlib import Path
import sys

from bench import run


def main(label):
    prompt = (
        "Write plain Python implementations of a word frequency counter, a "
        "binary search, a least-recently-used cache, and a function to parse "
        "CSV records. Include docstrings and unit tests for edge cases. "
        "Output Python code only."
    )
    opts = ["--ctx", "150512", "--chunk", "256", "--graph", "--reuse",
            "--stage", "--grouped", "--warp-select", "--argmax", "--gather",
            "--sample", "--seed", "730", "--anchor", "-1"]
    opts += Path("tools/square150.args").read_text().split()
    opts += ["--narrow", "--relocate", "--score-tiles"]
    os.environ["QWEN_EXE"] = str(Path("build") / (label + ".exe"))
    source = label + "-source"
    run(source, opts + ["--prompt", prompt, "--runs", "8", "--tokens", "768"])
    answers = Path("results") / source / "out.txt"
    folder = Path("results") / label
    run(label, opts + ["--file", str(answers), "--tokens", "1",
                       "--save-routing", str(folder / "routing.bin")])
    info = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (answers, folder / "routing.bin")}
    (folder / "inputs.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
