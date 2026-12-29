"""Measure adjacent 32-route panels on the frozen eight-chunk schedule."""
from collections import Counter
import sys

from window145 import BASE, B, CHUNK, digest, layouts, read, save, visits


def distribution():
    import numpy as np
    raw = BASE.with_suffix(".bin").read_bytes()
    assert digest(raw)==next(r["sha256"] for r in read(B/"v143-checks.csv") if r["item"]=="routes")
    routes = np.frombuffer(raw,np.uint8).reshape(40,192574,8)
    for sweep,sizes in layouts(True,True):
        pos = sweep["start"]*CHUNK
        for parts in sorted(set(sizes),reverse=True):
            n = parts*CHUNK
            windows = sizes.count(parts)
            if parts>1:
                for layer in range(2,40):
                    ids = routes[layer,pos:pos+n*windows]
                    assert np.all(np.diff(np.sort(ids.astype(np.int16),axis=1),axis=1)>0)
                    flat = ids.reshape(windows,n*8).astype(np.int32)
                    flat += np.arange(windows)[:,None]*256
                    counts = np.bincount(flat.ravel(),minlength=256*windows).reshape(windows,256)
                    assert counts.max()<=n
                    for i,c in enumerate(counts):
                        q = (c+3)//32
                        assert int(q.sum())<=(n+96)//4
                        yield dict(start=pos,layer=layer,parts=parts,window=i,active=int((c>0).sum()),
                                   full32=int((c//32).sum()),tiles32=int(q.sum()),tiles16=int(((c+3)//16%2).sum()),
                                   tiles8=int(((c+3)//8%2).sum()),tiles4=int(((c+3)%8>=4).sum()),
                                   pairs64=int((q//2).sum()),full64=int((c//64).sum()),
                                   rows32=int(np.minimum(c,q*32).sum()),rows64=int(np.minimum(c,q//2*64).sum()),
                                   **{f"n{k}":int(x) for k,x in enumerate(np.bincount(q,minlength=65))})
            pos += windows*n


def check():
    for i in range(2049):
        pairs,singles,tail = visits(i)[:3]
        assert ((i+3)//32,(i+3)//16%2,(i+3)//8%2,int((i+3)%8>=4))==(pairs//2,pairs%2,singles,tail)
    assert read(B/"v143-checks.csv")[1:]==read(B/"v147-checks.csv")[1:]
    data = iter(read(B/"v183-tiles.csv"))
    groups = iter(r for r in read(B/"v145-groups.csv") if int(r["wide"]))
    stages = iter(read(B/"v147-stages.csv"))
    totals = Counter()
    eight = Counter()
    for sweep,sizes in layouts(True,True):
        pos = sweep["start"]*CHUNK
        full = [n for n in sizes if n>1]
        order = [(l,n,i) for l in range(2,14) for i,n in enumerate(full)]
        order += [(l,n,i) for i,n in enumerate(full) for l in range(14,40)]
        times = {}
        for l,n,i in order:
            r = next(stages)
            assert (int(r["start_token"]),int(r["gate"]),int(r["chunks"]))==(pos,4 if l<24 else 5,n)
            times[l,i]=int(r["gate32_ns"])
        offset = 0
        for parts in sorted(set(full),reverse=True):
            by_gate = {4:Counter(),5:Counter()}
            for layer in range(2,40):
                ref = {k:int(v) for k,v in next(groups).items()}
                assert (ref["start"],ref["layer"],ref["parts"],ref["windows"])==(pos,layer,parts,sizes.count(parts))
                counts = Counter()
                for i in range(ref["windows"]):
                    r = {k:int(v) for k,v in next(data).items()}
                    assert (r["start"],r["layer"],r["parts"],r["window"])==(pos,layer,parts,i)
                    q = [r[f"n{k}"] for k in range(65)]
                    assert min(q)>=0 and sum(q)==256 and 256-q[0]<=r["active"]<=256
                    assert sum(q[parts*CHUNK//32+1:])==0
                    assert sum(k*x for k,x in enumerate(q))==r["tiles32"]
                    assert sum((k//2)*x for k,x in enumerate(q))==r["pairs64"]
                    for n,k in ((32,"tiles32"),(64,"pairs64")):
                        a,b,c = r[k],r[f"full{n}"],r[f"rows{n}"]
                        assert 0<=b<=a and n*a-3*(a-b)<=c<=n*a-(a-b)
                    assert r["rows64"]<=r["rows32"]<=r["rows64"]+32*(r["tiles32"]-2*r["pairs64"])
                    padded = sum(n*r[f"tiles{n}"] for n in (32,16,8,4))-parts*CHUNK*8
                    assert 0<=padded<=3*r["active"]
                    assert 0<=32*r["tiles32"]-r["rows32"]<=padded
                    r.update(padded=padded,assigned=parts*CHUNK*8,gate_ns=times[layer,i+offset])
                    r["covered_ns"] = r["gate_ns"]*2*r["pairs64"]/max(1,r["tiles32"])
                    counts.update(r)
                for n,name in ((32,"quads"),(16,"pairs"),(8,"singles"),(4,"tails")):
                    assert counts[f"tiles{n}"]==ref[name]
                by_gate[4 if layer<24 else 5].update(counts)
            for gate,c in by_gate.items():
                print(pos,parts,gate,"assignments, padding, 32, full 32, 64, full 64, active in 64, gate32 and covered s",
                      *(c[k] for k in ("assigned","padded","tiles32","full32","pairs64","full64","rows64")),
                      round(c["gate_ns"]/1e9,4),round(c["covered_ns"]/1e9,4))
                totals.update(c)
                if parts==8:
                    eight.update(c)
            pos += parts*CHUNK*sizes.count(parts)
            offset += sizes.count(parts)
    assert next(data,None) is next(groups,None) is next(stages,None) is None
    assert totals["assigned"]==750*CHUNK*8*38
    assert eight["assigned"]==93*8*CHUNK*8*38
    # Compared to two ordinary quads, each pair avoids one decode of
    # 512 gate and 512 up rows, with 2048 features apiece. Direct warps
    # double activation references. Exchanging warps store once, read twice.
    pairs = eight["pairs64"]
    decoded = pairs*1024*2048
    print("Eight chunks only: assigned, padded, 64 pairs, active in pairs, estimated covered seconds",
          eight["assigned"],eight["padded"],pairs,eight["rows64"],round(eight["covered_ns"]/1e9,5))
    print("Saved weight conversions, extra direct activation bytes, exchange shared bytes, CTA barriers",
          decoded,pairs*512*32*2048*4,decoded*3*4,pairs*128*8)
    print({k:totals[k] for k in ("assigned","padded","tiles32","full32","rows32","tiles16","tiles8","tiles4",
                                "pairs64","full64","rows64","gate_ns","covered_ns")})


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export needs the frozen review routes.")
    if sys.argv[1:]:
        save(183,"tiles",list(distribution()))
    check()
