"""Independent calibration from sampled answers in a synthetic Python project."""
from pathlib import Path
import hashlib
import json
import os
import sys

from bench import run


def main(label):
    folder = Path("results") / label
    path = Path("results") / (label + "-input.txt")
    if folder.exists() or path.exists():
        raise FileExistsError(label)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("Here are utility functions from a Python project.\n")
        for i in range(500):
            f.write(f"""
# helpers/batch{i}.py
def summarize_{i}(records, field="category"):
    counts = {{}}
    for record in records:
        name = record.get(field, "unknown")
        counts[name] = counts.get(name, 0) + 1
    return counts
""")
        f.write("""
Implement an independent Python library function to group records by multiple
fields and compute stable top categories, including counts and tied results.
Support iterable inputs. Use the standard library, include docstrings and
unit tests. Return a complete Python module without prose.
""")
    opts = ["--ctx","150512","--chunk","256","--graph","--reuse","--stage",
            "--grouped","--warp-select","--argmax","--gather","--sample",
            "--seed","903","--anchor","-1","--file",str(path),
            "--runs","16","--tokens","512","--answer-counts",
            "--save-routing",str(folder/"routing.bin")]
    flags = Path("tools/scatter150.args").read_text().split()
    flags[flags.index("--cache-decay")+1] = "1"
    opts += flags+["--dense-scatter","--short-keys","--paired-mix"]
    os.environ["QWEN_EXE"] = str(Path("build")/(label+".exe"))
    run(label,opts)
    inventory = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in (path,folder/"out.txt",folder/"routing.bin")}
    (folder/"source.json").write_text(json.dumps(inventory,indent=2))


if __name__=="__main__":
    main(sys.argv[1])
