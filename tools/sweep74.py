"""Independent schedule for delayed expert tails in a six-chunk prompt window."""
import csv
from itertools import accumulate

from opening58 import B
from sweep69 import Schedule
from window72 import sweeps


def save(name, rows):
    with (B/f"v74-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plan(agent):
    counts = sweeps(agent,88)
    assert counts==([269,242,170,70] if agent else [269,192,124])
    windows = sum(k//6 for k in counts)*38
    assert windows==(4674 if agent else 3648)
    ends = [n*256 for n in accumulate(counts)]
    logs = [f"future_sweep pos={end-count*256} chunks={count} borrowed={max(0,count-88)} "
            f"first_cache={3 if agent else 2} permanent=88"
            for count,end in zip(counts,ends,strict=True)]
    ends.extend([192384,192574] if agent else [150000])
    transfers, byte_count = (60,29192355840) if agent else (36,17515413504)
    return Schedule(ends, {
        "future_sweep ":logs,
        "sweep_space=":[f"sweep_space={166*2**20} sweep_copies={transfers} sweep_bytes={byte_count}"],
        "four_windows=":["four_windows=0"],
        "six_windows=":[f"six_windows={windows}"]},windows)
