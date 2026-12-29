"""Price exact sparse block filters against the captured FP32 score rows."""
import sys
from statistics import median

from index98 import CASES, SAMPLES
from opening58 import B, digest, read
from tiles94 import save

WIDTH = 512
LIMIT = 1024
POLICIES = ("bins512","pilot8","pilot16","pilot32")


def choose(bits):
    """Input order is ascending block ID. Prefer earlier IDs on a tie."""
    import numpy as np
    cutoff = np.partition(bits,len(bits)-WIDTH)[-WIDTH]
    above = np.flatnonzero(bits>cutoff)
    tied = np.flatnonzero(bits==cutoff)
    return np.sort(np.concatenate((above,tied[:WIDTH-len(above)])))


def filtered(bits):
    import numpy as np
    # Same monotone saturation as bucket() in parallel_select.cuh.
    bins = np.clip((bits >> 18).astype(np.int32)-119*32,0,511)
    descending = np.cumsum(np.bincount(bins,minlength=512)[::-1])
    edge = 511-np.searchsorted(descending,WIDTH)
    yield "bins512", np.flatnonzero(bins>=edge)
    # Sample only the current row. Aim for 768 candidates in all cases.
    for step in (8,16,32):
        pilot = bits[::step]
        rank = 768//step
        cutoff = np.partition(pilot,len(pilot)-rank)[-rank]
        yield f"pilot{step}",np.flatnonzero(bits>=cutoff)


def collect():
    import numpy as np
    samples = read(B/"v98-samples.csv")
    for (pos,layer),r in zip(CASES,samples,strict=True):
        assert (int(r["token"]),int(r["layer"]))==(pos,layer)
        data = (SAMPLES/f"{pos}-{layer}.bin").read_bytes()
        assert digest(data)==r["sha256"]
        offset = 256*512*4+(pos+256)//4*128*2
        ids = np.frombuffer(data,dtype="<i4",count=256*WIDTH,offset=offset).reshape(256,WIDTH)
        assert digest(ids.tobytes())==r["ids_sha256"]
        scores = np.frombuffer(data,dtype="<u4",offset=offset+ids.nbytes)
        assert len(scores)==int(r["scores"]) and scores.max()<0x7f800000
        cursor = 0
        for t,ref in enumerate(ids):
            n = (pos+t+1)//4
            bits = scores[cursor:cursor+n]
            cursor += n
            full = choose(bits)
            assert np.array_equal(ref,full)
            row = dict(token=pos,layer=layer,row=t,blocks=n)
            for name,kept in filtered(bits):
                # A bounded implementation must recompute the entire row
                # whenever a pilot cuts too deeply or storage overflows.
                if WIDTH<=len(kept)<=LIMIT:
                    actual = kept[choose(bits[kept])]
                    assert np.array_equal(ref,actual)
                row[name] = len(kept)
            yield row
        assert cursor==len(scores)


def check():
    records = read(B/"v135-filters.csv")
    assert len(records)==len(CASES)*256
    for i,r in enumerate(records):
        pos,layer = CASES[i//256]
        n = (pos+i%256+1)//4
        assert [int(r[k]) for k in ("token","layer","row","blocks")]==[pos,layer,i%256,n]
        assert all(0<int(r[k])<=n for k in POLICIES)
        assert int(r["bins512"])>=WIDTH
    total = 0
    for pos in (38400,116736,190464,None):
        group = [r for r in records if pos is None or int(r["token"])==pos]
        if pos is not None:
            assert len(group)==768
            total += sum(int(r["blocks"]) for r in group)
        for k in POLICIES:
            sizes = [int(r[k]) for r in group]
            below = sum(v<WIDTH for v in sizes)
            above = sum(v>LIMIT for v in sizes)
            print(pos or "all",k,"kept min/median/max",min(sizes),median(sizes),max(sizes),
                  "under/overflow",below,above,"usable",len(sizes)-below-above)
    print(total,"scores",len(records)*WIDTH,"selected IDs")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export requires v98 captures and NumPy.")
    if sys.argv[1:]:
        save(135,"filters",list(collect()))
    check()
