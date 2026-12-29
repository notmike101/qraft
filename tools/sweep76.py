"""Check the boundaries of residual loans against the late-layer consume order."""
import csv
import sys

from opening58 import B, read
from sweep69 import Schedule
import sweep74

CHUNK = 256
INPUT = 2308
PLANE = CHUNK * 8192 * 4
SHADOW = 646252544
JOURNAL = 90925060


def save(name,rows):
    with (B/f"v76-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def budget(agent,reserve,drain,*,space_mib=166):
    cap,late,count = (200960,7,751) if agent else (150512,8,585)
    # Directly fit one residual at a time. A plane is dead once copied
    # into scratch at the start of its final stage, before any KV writes.
    space = space_mib*2**20
    slots = space//PLANE+SHADOW//PLANE+JOURNAL//PLANE-reserve
    limit = reserve*PLANE//(INPUT*CHUNK)
    assert 0<reserve*PLANE<=SHADOW and slots>0
    start = 0
    while start<count:
        chunks = min(count-start,limit,slots)
        end = [0]*late
        while chunks<min(limit,count-start):
            n = chunks+1-slots
            prefix = min(late,n) if drain else n
            stripe = (n-1)//late
            if start+prefix+16*(stripe+1)>cap//CHUNK:
                break
            chunks += 1
        borrowed = max(0,chunks-slots)
        prefix = min(late,borrowed) if drain else borrowed
        for j in range(borrowed):
            stripe,layer = divmod(j,late)
            row = start+prefix+16*stripe
            assert row>=start+j+1 and row>=end[layer] and row+16<=cap//CHUNK
            end[layer] = row+16
        assert chunks*CHUNK*INPUT<=reserve*PLANE
        yield dict(case="agent" if agent else "fixed",reserve=reserve,drain=int(drain),
                   slots=slots,limit=limit,start=start,chunks=chunks,borrowed=borrowed,
                   prefix=prefix,peak_row=max(end)*CHUNK,groups=chunks//6*38,
                   singles=chunks%6*38,h2d=(15 if agent else 12)*486539264)
        start += chunks
    assert start==count


def plan(agent):
    rows = list(budget(agent,22,True))
    assert [r["chunks"] for r in rows]==([312,288,151] if agent else [312,213,60])
    assert all(r["limit"]==312 and r["slots"]==85 for r in rows)
    windows = sum(r["groups"] for r in rows)
    ends = [(r["start"]+r["chunks"])*CHUNK for r in rows]
    logs = [f"future_sweep pos={r['start']*CHUNK} chunks={r['chunks']} borrowed={r['borrowed']} "
            f"first_cache={3 if agent else 2} permanent=85" for r in rows]
    ends.extend([192384,192574] if agent else [150000])
    transfers = (15 if agent else 12)*len(rows)
    payload = sum(r["h2d"] for r in rows)
    return Schedule(ends,{
        "draft_shadow=":[f"draft_shadow={SHADOW} journal_scratch={JOURNAL} sweep_chunks=312 feature_offset={SHADOW}"],
        "future_sweep ":logs,
        "sweep_space=":[f"sweep_space={166*2**20} sweep_copies={transfers} sweep_bytes={payload}"],
        "four_windows=":["four_windows=0"],
        "six_windows=":[f"six_windows={windows}"]},windows)


def scenarios():
    for agent in (False,True):
        for reserve in range(19,26):
            for drain in (False,True):
                yield from budget(agent,reserve,drain)


def check():
    assert [{k:str(v) for k,v in r.items()} for r in scenarios()]==read(B/"v76-capacity.csv")
    for agent in (False,True):
        old = list(budget(agent,19,False))
        control = sweep74.plan(agent)
        assert [(r["start"]+r["chunks"])*CHUNK for r in old]==control.ends[:len(old)]
        assert sum(r["groups"] for r in old)==control.windows
        for reserve in range(19,26):
            for drain in (False,True):
                case = list(budget(agent,reserve,drain))
                assert sum(r["groups"]*6+r["singles"] for r in case)==(751 if agent else 585)*38
                assert all(r["peak_row"]<=(200960 if agent else 150512) for r in case)
        for reserve,drain in ((19,False),(22,False),(19,True),(22,True)):
            rows = list(budget(agent,reserve,drain))
            print(rows[0]["case"],reserve,drain,[r["chunks"] for r in rows],
                  "grouped/single, swept bytes",*(sum(r[k] for r in rows) for k in ("groups","singles","h2d")))
        assert plan(agent).windows==(4750 if agent else 3686)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("capacity",list(scenarios()))
    else:
        assert len(sys.argv)==1
    check()
