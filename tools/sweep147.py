"""Predict the mixed eight/six/single sweep from the live storage limits."""
from collections import Counter

from sweep69 import Schedule
from sweep76 import CHUNK, JOURNAL, SHADOW
from window145 import layouts, workspace


def plan(agent):
    rows = list(layouts(agent,True))
    assert [r["chunks"] for r,_ in rows]==([312,286,153] if agent else [312,211,62])
    assert all(r["limit"]==312 and r["slots"]==83 for r,_ in rows)
    counts = Counter(n for _,sizes in rows for n in sizes)
    six,eight = 38*counts[6],38*counts[8]
    assert (six,eight,counts[1])==((38,3534,1) if agent else (38,2736,3))
    ends = [(r["start"]+r["chunks"])*CHUNK for r,_ in rows]
    logs = [f"future_sweep pos={r['start']*CHUNK} chunks={r['chunks']} borrowed={r['borrowed']} "
            f"first_cache={3 if agent else 2} permanent=83" for r,_ in rows]
    ends.extend([192384,192574] if agent else [150000])
    transfers = (15 if agent else 12)*len(rows)
    payload = sum(r["h2d"] for r,_ in rows)
    return Schedule(ends,{
        "draft_shadow=":[f"draft_shadow={SHADOW} journal_scratch={JOURNAL} sweep_chunks=312 feature_offset={SHADOW}"],
        "future_sweep ":logs,
        "sweep_space=":[f"sweep_space={146*2**20} sweep_copies={transfers} sweep_bytes={payload}"],
        "four_windows=":["four_windows=0"],
        "six_windows=":[f"six_windows={six}"],
        "eight_windows=":[f"eight_windows={eight}"]},six+eight)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    workspace()
    for agent in (False,True):
        print(plan(agent))
