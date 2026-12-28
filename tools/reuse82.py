"""Offline count of available same-expert pairs at matched prompt positions."""
import sys

from opening58 import B, digest, read
from session82 import BASE, save


def visits(n):
    # full = regular 8-route tiles. A remainder in [1,4] is a separate tail.
    full = (n+3)//8
    pairs = full//2
    singles = full%2
    short = max(n-8*full,0)
    paired = min(n,16*pairs)
    return pairs,singles,int(short>0),paired,n-paired-short,short


def measure():
    import numpy as np
    trace = BASE.with_suffix(".bin").read_bytes()
    routes, = [r for r in read(B/"v82-checks.csv") if r["item"]=="routes"]
    assert digest(trace)==routes["sha256"]
    data = np.frombuffer(trace,dtype=np.uint8).reshape(40,192574,8)
    table = np.array([visits(i) for i in range(1537)],dtype=np.int64)
    for span in read(B/"v82-sweeps.csv"):
        start = int(span["start_token"])
        length = int(span["chunks"])//6*1536
        for layer in range(2,40):
            # The short comparison deliberately excludes the same leftovers.
            ids = data[layer,start:start+length]
            assert np.all(np.diff(np.sort(ids,axis=1),axis=1)>0)
            for width in (256,1536):
                windows = length//width
                flat = ids.reshape(windows,width*8).astype(np.int32)
                flat += np.arange(windows,dtype=np.int32)[:,None]*256
                counts = np.bincount(flat.ravel(),minlength=windows*256).reshape(windows,256)
                assert int(counts.max())<=width
                live = table[counts].sum(axis=1)
                assert np.all(live[:,3:].sum(axis=1)==8*width)
                assert np.all(2*live[:,0]+live[:,1]<=width+96)
                assert np.all(live[:,1:3]<=256)
                pairs,singles,tails,p,s,t = map(int,live.sum(axis=0))
                # Potential wider groups only. No quad dispatch in v82.
                quads = (counts+3)//32
                wider = np.minimum(counts,32*quads)
                yield dict(start=start,layer=layer,batch=width,windows=windows,pairs=pairs,singles=singles,
                           tails=tails,paired_routes=p,single_routes=s,tail_routes=t,
                           potential_quads=int(quads.sum()),potential_routes=int(wider.sum()))


def check():
    for n in range(1537):
        regular = [min(n-j,8) for j in range(0,n,8) if n-j>4]
        short = n-sum(regular)
        pairs = len(regular)//2
        assert visits(n)==(pairs,len(regular)%2,int(short>0),sum(regular[:2*pairs]),
                           sum(regular[2*pairs:]),short)
    rows = read(B/"v82-reuse.csv")
    spans = read(B/"v82-sweeps.csv")
    expected = {(int(r["start_token"]),l,w):int(r["chunks"])//6*1536//w
                for r in spans for l in range(2,40) for w in (256,1536)}
    for r in rows:
        start,l,w,n,a,b,c,x,y,z,q,h = map(int,r.values())
        assert 2*q<=a and 29*q<=h<=32*q and h<=x
        assert expected.pop((start,l,w))==n
        assert 0<=2*a+b<=n*(w+96) and 0<=max(b,c)<=n*256
        assert 13*a<=x<=16*a and 5*b<=y<=8*b and c<=z<=4*c
        assert x+y+z==8*n*w
    assert not expected
    for w in (256,1536):
        group = [r for r in rows if int(r["batch"])==w]
        def count(k):
            return sum(int(r[k]) for r in group)
        print(w,"potential 32-route groups, coverage %, pair tile visits saved %",
              count("potential_quads"),round(100*count("potential_routes")/(count("windows")*8*w),3),
              round(100*count("potential_quads")/count("pairs"),3))
        before = 2*count("pairs")+count("singles")
        print(w,"windows, regular tiles, pairs, paired routes, total routes, pair coverage %",
              count("windows"),before,count("pairs"),count("paired_routes"),count("windows")*8*w,
              round(100*count("paired_routes")/(count("windows")*8*w),3))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("reuse",list(measure()))
    else:
        assert len(sys.argv)==1
    check()
