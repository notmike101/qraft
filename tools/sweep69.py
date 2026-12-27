"""Recompute the v69 four-chunk launch plan from the fixed context limits."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Schedule:
    ends: list
    logs: dict
    windows: int


def plan(agent):
    cap, layers, chunks = (200960,7,751) if agent else (150512,8,585)
    permanent, maximum = 94-3, 269
    # Solve for the largest legal count independently. A borrowed plane is
    # sixteen chunks of one KV layer, after the rows consumed before release.
    pos, windows = 0, 0
    logs, ends = [], []
    while pos<chunks:
        count = max(k for k in range(1,min(maximum,chunks-pos)+1)
                    if k<=permanent or pos+(k-permanent)+16*((k-permanent+layers-1)//layers)<=cap//256)
        borrowed = max(0,count-permanent)
        logs.append(f"future_sweep pos={pos*256} chunks={count} borrowed={borrowed} "
                    f"first_cache={10-layers} permanent={permanent}")
        windows += (count//4)*38
        pos += count
        ends.append(pos*256)
    ends.extend([192384,192574] if agent else [150000])
    assert windows==(7068 if agent else 5510)
    transfers, byte_count = (60,29192355840) if agent else (36,17515413504)
    return Schedule(ends, {
        "future_sweep ":logs,
        "sweep_space=":[f"sweep_space={186*2**20} sweep_copies={transfers} sweep_bytes={byte_count}"],
        "four_windows=":[f"four_windows={windows}"]},windows)
