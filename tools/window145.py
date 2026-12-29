"""Screen eight-chunk expert grouping on the complete routed review prefix."""
from collections import Counter
import sys

from opening58 import B, digest, read
from reuse82 import visits
import route_cost
from session143 import BASE
from sweep76 import budget, CHUNK, INPUT
from tiles94 import save

STAGES = {"gate32":"quads","gate16":"pairs","gate8":"singles","gate4":"tails",
          "down16":"down_pairs","down8":"singles","down4":"tails"}


def layouts(agent,wide):
    # One retained six-chunk group is cheaper than six singleton fallbacks.
    span = 8 if wide else 6
    for sweep in budget(agent,22,True,space_mib=146 if wide else 166):
        n,r = divmod(sweep["chunks"],span)
        sizes = [span]*n+[6]*(r//6)+[1]*(r%6)
        assert sum(sizes)==sweep["chunks"]
        yield sweep,sizes


def workspace():
    # These are byte counts only. Alias lifetimes need a separate kernel test.
    mib = 1<<20
    n = CHUNK*8
    assert ((8-2)*8192+8*2048)*CHUNK*4==64*mib
    # The live records can extend beyond up into the beginning of act.
    # A shifted lo at offset 1 MiB in act keeps all 8 coefficient planes.
    assert n*INPUT<=5*mib and n*260*4<=3*mib
    # Contiguous scratch.normalized through scratch.coeff inclusive.
    reusable = CHUNK*4*sum((8192,8192,260,2048,2048,12288,64,4096,512,512,512,128,256,8))
    long_rows = 2*(n+96)
    panel = long_rows*2048*4*4
    activation = (long_rows+256)*512*4*4
    assert n*(16384+512)*4<=panel and n*4096*4<=activation<=reusable
    align = lambda b: (b+255)//256*256
    groups = 4*(256+n*256+3*(n+256)+2)
    index = 4*(3+long_rows//4+256)
    layout = sum(map(align,(panel,groups,index,n*256*4,n*8*4,n*8*4,n*4)))
    partial = CHUNK*16*33*258*4
    for cap in (150512,200960):
        available = partial + CHUNK*((cap+3)//4)*4
        assert partial<panel<layout<=available
        print(cap,"partial + scores MiB, required",available/mib,layout/mib)
    print("normalized to coeff MiB, activation",reusable/mib,activation/mib)


def capture(*,schedule=layouts,maximum=8):
    import numpy as np
    raw = BASE.with_suffix(".bin").read_bytes()
    fingerprint, = (r for r in read(B/"v143-checks.csv") if r["item"]=="routes")
    assert digest(raw)==fingerprint["sha256"]
    routes = np.frombuffer(raw,np.uint8).reshape(40,192574,8)
    lookup = np.array([visits(n)[:3] for n in range(maximum*CHUNK+1)])
    for wide in (False,True):
        for sweep,sizes in schedule(True,wide):
            assert max(sizes)<=maximum
            pos = sweep["start"]*CHUNK
            for parts in sorted(set(sizes),reverse=True):
                n = parts*CHUNK
                windows = sizes.count(parts)
                if parts>1:
                    for layer in range(2,40):
                        ids = routes[layer,pos:pos+n*windows]
                        assert np.all(np.diff(np.sort(ids.astype(np.int16),axis=1),axis=1)>0)
                        flat = ids.reshape(windows,n*8).astype(np.int32)
                        flat += np.arange(windows,dtype=np.int32)[:,None]*256
                        counts = np.bincount(flat.ravel(),minlength=256*windows).reshape(windows,256)
                        assert int(counts.max())<=n
                        pairs,singles,tails = lookup[counts].transpose(2,0,1)
                        assert np.all((2*pairs+singles).sum(1)<=n+96)
                        quads = pairs//2
                        residual = pairs%2
                        assert np.all(quads.sum(1)<=(n+96)//4)
                        yield dict(wide=int(wide),start=pos,layer=layer,parts=parts,windows=windows,
                                   assignments=int(counts.sum()),quads=int(quads.sum()),pairs=int(residual.sum()),
                                   singles=int(singles.sum()),tails=int(tails.sum()),down_pairs=int(pairs.sum()))
                pos += windows*n
            assert pos==CHUNK*(sweep["start"]+sweep["chunks"])


def layer_times():
    rows = read(B/"v145-stages.csv")
    route_cost.verify(rows,143)
    costs = {layer:Counter() for layer in range(2,40)}
    for s in read(B/"v143-sweeps.csv"):
        n = int(s["chunks"])//6
        sweep = [r for r in rows if r["start_token"]==s["start_token"]]
        # Layer-major through layer 13, then a window-major resident suffix.
        for i,r in enumerate(sweep):
            layer = 2+i//n if i<12*n else 14+(i-12*n)%26
            assert int(r["down"])==(5 if layer<16 else 6)
            costs[layer].update({key:int(r[key+"_ns"]) for key in STAGES})
    return costs


def check():
    workspace()
    for agent in (False,True):
        for wide in (False,True):
            spans,parts = zip(*layouts(agent,wide))
            counts = Counter(sum(parts,[]))
            assert len(spans)==3 and counts[1]==(1 if agent else 3)
            assert sum(k*v for k,v in counts.items())==(751 if agent else 585)
            print("review" if agent else "fixed",wide,[s["chunks"] for s in spans],dict(counts))
    ref = {(int(r["start"]),int(r["layer"])):r for r in read(B/"v118-tail.csv")}
    totals = [{layer:Counter() for layer in range(2,40)} for _ in range(2)]
    rows = iter(read(B/"v145-groups.csv"))
    for wide in (0,1):
        for s,parts in layouts(True,wide):
            start = CHUNK*s["start"]
            for size in sorted(set(parts),reverse=True):
                if size==1:
                    continue
                n = size*CHUNK
                windows = parts.count(size)
                for layer in range(2,40):
                    r = {k:int(v) for k,v in next(rows).items()}
                    assert (r["wide"],r["start"],r["layer"],r["parts"],r["windows"])==(wide,start,layer,size,windows)
                    assert r["assignments"]==n*8*windows
                    assert r["down_pairs"]==2*r["quads"]+r["pairs"]
                    assert 2*r["down_pairs"]+r["singles"]<=(n+96)*windows
                    assert all(0<r[k]<=256*windows for k in ("pairs","singles","tails"))
                    if not wide:
                        old = ref.pop((start,layer))
                        assert all(r[k]==int(old[k]) for k in ("windows","quads","pairs","singles","tails"))
                    totals[wide][layer].update(r)
                start += n*windows
    assert next(rows,None) is None and not ref
    times = layer_times()
    saves = {}
    for key,tile in STAGES.items():
        a,b = totals
        count = [sum(layer[tile] for layer in arm.values()) for arm in totals]
        baseline = sum(t[key] for t in times.values())
        # Charge all grid time in proportion to active tiles as a screen.
        # Inactive block launches, queueing and different residency can
        # invalidate this model. Price them only in a real strip test.
        estimate = sum(t[key]*b[layer][tile]/a[layer][tile] for layer,t in times.items())
        saves[key] = baseline-estimate
        print(key,*count,"base/model/saved s",*(round(x/1e9,5) for x in (baseline,estimate,saves[key])))
    print("Modeled seconds across seven products",round(sum(saves.values())/1e9,5))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export requires the private v143 Systems and route captures.")
    if sys.argv[1:]:
        stages = list(route_cost.capture(BASE,143))
        route_cost.verify(stages,143)
        save(145,"stages",stages)
        save(145,"groups",list(capture()))
    check()
