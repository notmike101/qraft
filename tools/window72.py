"""Feasibility screen for larger expert groups. No new inference mode."""
from itertools import accumulate
import sys

from opening58 import B, digest, read
from retire72 import save
from session71 import ROUTES
from sweep69 import plan

MIB = 1 << 20
CHUNK = 256


def sweeps(agent,permanent):
    cap,layers,chunks = (200960,7,751) if agent else (150512,8,585)
    groups = []
    start = 0
    while start<chunks:
        n = max(k for k in range(1,min(269,chunks-start)+1) if
                k<=permanent or start+(k-permanent)+16*((k-permanent+layers-1)//layers)<=cap//256)
        groups.append(n)
        start += n
    return groups


def layout():
    # Existing attention partials and FFN plan, with one important change.
    # Reserve the full gate input OR only its regular tiles until projection.
    # Stage tails in a dead range after processing the regular tiles.
    slots = CHUNK*6
    assert 6*(4+1152*2)<=4096*4 and 6*260<=4096
    regular = 2*(slots+96)
    activation = (regular+256)*512*4*4
    bank = CHUNK*16*33*258*4
    groups = (256*(1+slots)+3*(slots+256)+2)*4
    index = (regular//4+256+2)*4
    misc = sum((n+255)//256*256 for n in
               (groups,index,slots*256*4,slots*8*4,slots*8*4,slots*4))
    projection = regular*2048*4*4+activation
    down = slots*16384*4
    shared = slots*(16384+2048+2048+512)*4
    assert down<=regular*2048*4*4
    assert max(projection,shared)+misc<=bank<5*activation+misc
    # Two residuals use existing scratch, then four residuals and six inputs.
    borrowed = slots*2048*4+4*CHUNK*8192*4
    assert borrowed==44*MIB
    for agent in (False,True):
        for name,parts,permanent in [("four",4,91),("six_external",6,85),("six_delayed",6,88)]:
            counts = sweeps(agent,permanent)
            if name=="four":
                assert list(accumulate(counts))==[
                    n//CHUNK for n in plan(agent).ends[:len(counts)]]
            yield dict(case="agent" if agent else "fixed",plan=name,permanent=permanent,
                       counts=" ".join(map(str,counts)),sweeps=len(counts),
                       groups=sum(n//parts for n in counts)*38,
                       singles=sum(n%parts for n in counts)*38,
                       spare_bytes=bank-projection-misc if name=="six_delayed" else "")


def scan():
    import numpy as np
    expected = next(r for r in read(B/"v71-checks.csv") if r["item"]=="routes")
    assert digest(ROUTES.read_bytes())==expected["sha256"]
    trace = np.fromfile(ROUTES,dtype="u1").reshape(40,192574,8)
    for parts,permanent in ((4,91),(6,88)):
        start = 0
        for count in sweeps(True,permanent):
            end = start+count*CHUNK
            for layer in range(2,40):
                step = parts*CHUNK
                widths = [step]*(count//parts)+[CHUNK]*(count%parts)
                p = start
                pairs = singles = tails = peak = 0
                for width in widths:
                    rows = np.bincount(trace[layer,p:p+width].ravel(),minlength=256)
                    whole = (rows+3)//8
                    assert rows.sum()==width*8 and rows.max()<=width and whole.sum()<=width+96
                    pairs += int((whole//2).sum())
                    singles += int((whole%2).sum())
                    tails += int((rows>whole*8).sum())
                    peak = max(peak,int(rows.max()))
                    p += width
                assert p==end
                stride = 1152 if layer<24 else 1408
                yield dict(parts=parts,start=start,positions=end-start,layer=layer,
                           pairs=pairs,singles=singles,tails=tails,peak=peak,
                           logical_gate_up_bytes=(pairs+singles+tails)*2*512*stride)
            start = end
        assert start==192256


def check():
    assert [{k:str(v) for k,v in r.items()} for r in layout()]==read(B/"v72-capacity.csv")
    rows = iter(read(B/"v72-six.csv"))
    for parts,permanent in ((4,91),(6,88)):
        start = work = padded = 0
        for count in sweeps(True,permanent):
            for layer in range(2,40):
                r = next(rows)
                assert [int(r[k]) for k in ("parts","start","positions","layer")]==[parts,start,count*CHUNK,layer]
                pairs,singles,tails = [int(r[k]) for k in ("pairs","singles","tails")]
                assert min(pairs,singles,tails)>=0 and 0<int(r["peak"])<=parts*CHUNK
                allocated = 16*pairs+8*singles+4*tails
                assert count*CHUNK*8<=allocated<=count*CHUNK*8+3*(count//parts+count%parts)*256
                padded += allocated
                value = (pairs+singles+tails)*1024*(1152 if layer<24 else 1408)
                assert int(r["logical_gate_up_bytes"])==value
                work += value
            start += count*CHUNK
        print(parts,"chunks, logical bytes",work,"allocated slots",padded)
    assert next(rows,None) is None


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("capacity",list(layout()))
        save("six",list(scan()))
    else:
        assert len(sys.argv)==1
    check()
