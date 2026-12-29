"""Account for shared-vector traffic and barriers in an exact 64-row Q8 tile."""
import sys

import numpy as np

from issue90 import SAMPLES_ORDER, SAMPLES
from opening58 import B, digest, read
from tiles94 import save


def costs(scales):
    """One warp owns four rows. Each distinct scale is produced by its first warp."""
    m,k = scales.shape
    assert m%64==0
    # Separate equality classes by 64-row tile and by 32-column scale group.
    words = scales.reshape(m//64,16,4,k).transpose(0,3,1,2).reshape(-1,16,4)
    tag = np.arange(len(words),dtype=np.int64)[:,None,None]*65536
    ids = words+tag
    # One local vector per (warp, scale). Reuse within a warp is free here.
    unique_warp = np.ones_like(ids,dtype=bool)
    for j in range(1,4):
        unique_warp[:,:,j] = np.all(ids[:,:,j,None]!=ids[:,:,:j],axis=2)
    keys,warps = np.unique(ids[unique_warp],return_counts=True)
    stores = np.bincount(keys[warps>1]//65536,minlength=len(words))
    return dict(distinct=len(keys),local=int(ids.size-unique_warp.sum()),
                stores=int(stores.sum()),loads=int((warps-1).sum()),
                peak=int(stores.max()),active=int(np.count_nonzero(stores)))


def capture():
    for trace,(phase,key,pos,layer,n,m) in zip(read(B/"v90-compute.csv"),SAMPLES_ORDER,strict=True):
        raw = (SAMPLES/f"{pos}-{layer}-{n}-{m}.bin").read_bytes()
        assert digest(raw)==trace["sample_sha256"]
        scales = np.frombuffer(raw,dtype="<u2",count=m*n//32,offset=m*n).reshape(m,n//32)
        yield dict(phase=phase,projection=key,token=pos,layer=layer,**costs(scales))


def check():
    a = np.zeros((64,1),dtype=np.uint16)
    assert costs(a)==dict(distinct=1,local=48,stores=1,loads=15,peak=1,active=1)
    a[:,0]=np.arange(64)%32
    assert costs(a)==dict(distinct=32,local=0,stores=32,loads=32,peak=32,active=1)
    a[:,0]=np.arange(64)
    assert costs(a)==dict(distinct=64,local=0,stores=0,loads=0,peak=0,active=0)
    counts = read(B/"v159-sharing.csv")
    base = read(B/"v156-scales.csv")
    trace = read(B/"v90-compute.csv")
    products = read(B/"v154-products.csv")
    assert len(counts)==9
    totals = np.zeros(4)
    volume = 0
    for i,(r,ref) in enumerate(zip(counts,trace,strict=True)):
        assert all(r[k]==ref[k] for k in ("phase","projection","token","layer"))
        matches = {int(x["rows"]):int(x["distinct"]) for x in base
                   if x["projection"]==r["projection"] and x["phase"]==r["phase"]}
        n,m = int(ref["inputs"]),int(ref["outputs"])
        words = n*m//32
        distinct,local,stores,loads,peak,active = [int(r[k]) for k in
                                  ("distinct","local","stores","loads","peak","active")]
        assert distinct==matches[64] and words-local==matches[4]==distinct+loads
        assert active<=stores<=loads<=15*stores and active<=words//64 and peak<=32
        assert int(ref["registers"])*512>65536
        entry, = [x for x in products if int(x["inputs"])==n and int(x["outputs"])==m
                  and int(x["start_token"])==[0,79872,152320][i//3]]
        # 16 warps per CTA. Evaluate eight positions instead of sixteen to
        # allow up to 128 registers/thread. Preserve existing FMUL and FMA counts.
        t = int(entry["elapsed_ns"])/1e9
        avoided = (words-distinct)*8
        moves = (loads+stores)*2  # float4 per thread, twice
        barriers = active*16*2   # publish, retire before overwrite
        choices = words          # one per row, no metadata loads
        prices = np.array([avoided,avoided-moves,avoided-moves-barriers,
                           avoided-moves-barriers-choices])
        totals += prices*32*t/int(ref["inst"])
        volume += (loads+stores)*32*256*4*int(entry["calls"])
        print(ref["phase"],ref["projection"],"peak KiB",peak,"active %",round(6400*active/words,3),
              "saved warp instructions per eight positions",*prices)
    print("Modeled shared TB",round(volume/1e12,4),"issue sensitivity s raw / moves / sync / decisions",
          *totals.round(5))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export requires private v90 Q8 samples.")
    if sys.argv[1:]:
        save(159,"sharing",list(capture()))
    check()
