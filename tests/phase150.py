"""Check scratch switching over a partial sparse block, two branches and forced eviction."""
from pathlib import Path
import sys

name = sys.argv[1]
folder = Path("results") / name
lines = (folder / "log.txt").read_text().splitlines()
assert [s for s in lines if s.startswith("cached=")] == [
    "cached=0 evaluated=2437", "cached=2051 evaluated=386",
    "cached=0 evaluated=2437", "cached=0 evaluated=2437",
]
heads = [(folder / ("head.f32" + str(i))).read_bytes() for i in range(4)]
assert len(heads[0]) == len(heads[1]) == 248320 * 4
assert heads[0] != heads[1]
assert heads[:2] == heads[2:]
assert sum(s.startswith("bank_init ") for s in lines) == 4
outputs = [s for s in lines if s.startswith("generated_ids ")]
assert len(outputs) == 4 and outputs[:2] == outputs[2:]
print("exactly matched both distinct 248320-logit arrays and greedy outputs after eviction")
