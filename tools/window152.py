"""Price ten-chunk grouping on the frozen v147 routes, with unchanged product shapes."""
from collections import Counter
import sys

from opening58 import B, read
from quad83 import coverage
from sweep76 import budget, CHUNK, INPUT
from tiles94 import save
from window145 import STAGES, capture, layouts


def windows(count):
    """Prefer the most tens, with eights to avoid extra single chunks."""
    for tens in reversed(range(count//10+1)):
        eights,rest = divmod(count-10*tens,8)
        if rest==count%2:
            return [10]*tens+[8]*eights+[1]*rest
    raise ValueError("no ten/eight decomposition")


def proposed(agent,wide):
    if not wide:
        yield from layouts(agent,True)
        return
    for sweep in budget(agent,22,True,space_mib=120):
        yield sweep,windows(sweep["chunks"])


def capacity():
    # Keep the same 210 MiB allocation. Move records to the last six
    # MiB of the window reserve so up and the start of act can be reused.
    mib = 1<<20
    batch = CHUNK*10
    extra = CHUNK*4*(8*8192+10*2048)
    assert extra==84*mib and extra+INPUT*batch<=90*mib
    mixer = batch*260*4
    dead = CHUNK*4*sum((8192,8192,260,2048,2048,12288,64,4096,512,512,512,128,256,8,4096,4096))
    long_rows = 2*(batch+96)
    activation = (long_rows+256)*512*4*4
    assert mixer<=CHUNK*4096*4 and batch*4096*4<=activation<=dead-mixer
    panel = long_rows*2048*4*4
    assert batch*(16384+512)*4<=panel
    # route() finishes consuming logits before stageGateWindow writes the panel.
    # These byte checks do not authorize aliasing in a running engine.
    groups = 4*(256+batch*256+3*(batch+256)+2)
    index = 4*(3+long_rows//4+256)
    required = sum((x+255)//256*256 for x in (panel,groups,index,batch*8*4,batch*8*4,batch*4))
    for cap in (150512,200960):
        available = CHUNK*4*(16*33*258+(cap+3)//4)
        assert required<=available
        print(cap,"panel loan required/available MiB",required/mib,available/mib)
    print("activation, available MiB",activation/mib,(dead-mixer)/mib)
    for agent in (False,True):
        old,new = (list(proposed(agent,w)) for w in (False,True))
        assert len(old)==len(new)==3
        assert sum(s["h2d"] for s,_ in new)==sum(s["h2d"] for s,_ in old)
        assert all(s["slots"]==80 and s["limit"]==312 for s,_ in new)
        assert all(sum(sizes)==s["chunks"] for s,sizes in new)
        assert sum(s["chunks"] for s,_ in new)==(751 if agent else 585)
        assert len(list(budget(agent,22,True,space_mib=112)))==(4 if agent else 3)
        print("review" if agent else "fixed",[s["chunks"] for s,_ in new],
              dict(Counter(n for _,sizes in new for n in sizes)))


def prices():
    # Stop layer 14 is resident. The last 26 layers visit each window together.
    data = iter(read(B/"v147-stages.csv"))
    costs = {layer:Counter() for layer in range(2,40)}
    for sweep,sizes in layouts(True,True):
        batches = [n for n in sizes if n>1]
        order = [(l,n) for l in range(2,14) for n in batches]
        order += [(l,n) for n in batches for l in range(14,40)]
        for l,n in order:
            r = next(data)
            assert int(r["start_token"])==CHUNK*sweep["start"] and int(r["chunks"])==n
            assert int(r["gate"])==(4 if l<24 else 5) and int(r["down"])==(5 if l<16 else 6)
            costs[l].update({k:int(r[k+"_ns"]) for k in STAGES})
    assert next(data,None) is None
    return costs


def compare(data):
    old = [r for r in read(B/"v145-groups.csv") if r["wide"]=="1"]
    assert [dict(r,wide="1") for r in data if r["wide"]=="0"]==old
    rows = iter(data)
    totals = []
    for wide in (0,1):
        arm = {l:Counter() for l in range(2,40)}
        for sweep,sizes in proposed(True,wide):
            start = sweep["start"]*CHUNK
            for size in sorted(set(sizes)-{1},reverse=True):
                count = sizes.count(size)
                n = size*CHUNK
                for l in arm:
                    r = {k:int(v) for k,v in next(rows).items()}
                    assert (r["wide"],r["start"],r["layer"],r["parts"],r["windows"])==(wide,start,l,size,count)
                    assert r["assignments"]==n*8*count
                    assert r["down_pairs"]==2*r["quads"]+r["pairs"]
                    assert 2*r["down_pairs"]+r["singles"]<=(n+96)*count
                    assert all(0<=r[k]<=256*count for k in ("pairs","singles","tails"))
                    arm[l].update(r)
                start += count*n
        assert all(v["assignments"]==750*256*8 for v in arm.values())
        totals.append(arm)
    assert next(rows,None) is None
    a,b = totals
    costs = prices()
    for key,tile in STAGES.items():
        base = sum(t[key] for t in costs.values())
        estimate = sum(t[key]*b[l][tile]/a[l][tile] for l,t in costs.items())
        yield dict(stage=key,old_tiles=sum(v[tile] for v in a.values()),new_tiles=sum(v[tile] for v in b.values()),
                   measured_ns=base,modeled_ns=round(estimate),saved_ns=base-round(estimate))


def check():
    capacity()
    coverage(2560)
    table = list(compare(read(B/"v152-groups.csv")))
    assert [{k:str(v) for k,v in r.items()} for r in table]==read(B/"v152-cost.csv")
    for r in table:
        print(r["stage"],r["old_tiles"],r["new_tiles"],"saved s",round(r["saved_ns"]/1e9,5))
    print("Modeled saving over seven grids, s",sum(r["saved_ns"] for r in table)/1e9)


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export requires the private review routes.")
    if sys.argv[1:]:
        assert read(B/"v143-checks.csv")[1:]==read(B/"v147-checks.csv")[1:]
        save(152,"groups",list(capture(schedule=proposed,maximum=10)))
        save(152,"cost",list(compare(read(B/"v152-groups.csv"))))
    check()
