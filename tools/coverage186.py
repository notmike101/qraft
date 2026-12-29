"""Price a current-window FP32 gate cache without touching the model or any prompts."""
from collections import Counter, defaultdict
import sys

from six172 import B, read, spare


def report():
    panels = list(read(B/"v183-tiles.csv"))
    visits = defaultdict(Counter)
    for r in panels:
        if r["parts"]!="8":
            continue
        key = int(r["start"]),4 if int(r["layer"])<24 else 5
        counts = [q for q in range(64,-1,-1) for _ in range(int(r[f"n{q}"]))]
        assert len(counts)==256 and sum(counts)==int(r["tiles32"])
        visits[key].update(windows=1,tiles=sum(counts),planes=sum(x>0 for x in counts[:3]),
                           hit=sum(counts[:3]),best=sum(counts[:5]))
    # Three 2048 x 512 gate/up pairs of FP32 weights plus metadata.
    selection = (2+3+3*64+536)*4
    data = 2048*512*2*4
    used = ((selection+255)//256)*256 + 3*data + 256
    assert used<=spare(150512)<4*data and 5*data<spare(200960)
    print("Bytes with guard, fixed spare after cache",used,spare(150512)-used)
    totals = defaultdict(Counter)
    for key,c in sorted(visits.items()):
        start,bits = key
        assert c["planes"]==c["windows"]*3
        assert 0<c["hit"]<=192*c["windows"] and c["hit"]<=c["best"]<=c["tiles"]
        totals[bits].update(c)
        print(start,bits,"windows, tiles, top three, top five",c["windows"],c["tiles"],c["hit"],c["best"])
    for bits,c in totals.items():
        # One fresh read of each selected compact plane plus a write to
        # temporary storage. Weight accesses exclude activation traffic.
        packed = 2*(589824 if bits==4 else 720896)
        setup = c["planes"]*(packed+data)
        extra = c["hit"]*(data-packed)
        print(bits,"tiles, hits, fraction %, setup and extra logical weight GB",c["tiles"],c["hit"],
              round(100*c["hit"]/c["tiles"],3),round(setup/1e9,3),round(extra/1e9,3))
    assert sum(c["tiles"] for c in totals.values())==1517604


if __name__=="__main__":
    if not __debug__ or sys.argv[1:]:
        raise SystemExit("Use assertions. No arguments needed.")
    report()
