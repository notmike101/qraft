"""Price exact Q8 scale reuse on private v90 weights without evaluating future answers."""
import sys

import numpy as np

from issue90 import SAMPLES, SAMPLES_ORDER
from opening58 import B, digest, read
from tiles94 import save

WIDTHS = (4,16,64,256)


def unique_count(scales,width):
    """Count distinct FP16 bit patterns per aligned row tile and 32-input group."""
    m,k = scales.shape
    assert m%width==0
    ordered = np.sort(scales.reshape(m//width,width,k),axis=1)
    return ordered.shape[0]*k+int(np.count_nonzero(ordered[:,1:]!=ordered[:,:-1]))


def capture():
    for r,(phase,key,pos,layer,n,m) in zip(read(B/"v90-compute.csv"),SAMPLES_ORDER,strict=True):
        raw = (SAMPLES/f"{pos}-{layer}-{n}-{m}.bin").read_bytes()
        assert digest(raw)==r["sample_sha256"] and len(raw)==m*n*34//32+256*4*(n+m)
        scales = np.frombuffer(raw,dtype="<u2",count=m*n//32,offset=m*n).reshape(m,n//32)
        assert np.isfinite(scales.view("<f2")).all()
        for width in (*WIDTHS,m):
            yield dict(phase=phase,projection=key,token=pos,layer=layer,inputs=n,outputs=m,
                       rows=width,scale_words=scales.size,distinct=unique_count(scales,width))


def check():
    sample = np.array([[1,2],[1,3],[1,3],[2,3]],dtype=np.uint16)
    assert [unique_count(sample,w) for w in (1,2,4)]==[8,6,4]
    it = iter(read(B/"v156-scales.csv"))
    products = read(B/"v154-products.csv")
    totals = np.zeros(5)
    seconds = 0.
    for trace,(phase,key,pos,layer,n,m) in zip(read(B/"v90-compute.csv"),SAMPLES_ORDER,strict=True):
        ref, = [r for r in products if int(r["inputs"])==n and int(r["outputs"])==m
                and int(r["start_token"])==max(int(x["start_token"]) for x in products if int(x["start_token"])<=pos)]
        count = n*m//32
        last = count
        fractions = []
        for width in (*WIDTHS,m):
            r = next(it)
            assert (r["phase"],r["projection"])==(phase,key)
            assert [int(r[k]) for k in ("token","layer","inputs","outputs","rows","scale_words")]==[
                pos,layer,n,m,width,count]
            distinct = int(r["distinct"])
            assert count//width<=distinct<=last
            last = distinct
            fractions.append((count-distinct)/count)
        # Each 32-input group uses 256 activation-scale warp multiplies per row.
        # Ideal issue-only sensitivity. Excludes dispatch, shuffles and extra loads.
        t = int(ref["elapsed_ns"])/1e9
        seconds += t
        totals += t*np.array(fractions)*count*256/int(trace["inst"])
        print(phase,key,"duplicates %",*(round(100*f,4) for f in fractions),
              "all-row FP32 table MiB",last*32*256*4/2**20)
    assert next(it,None) is None
    print("Sampled shapes, summed GPU s",round(seconds,5))
    print("Instruction-proportional seconds at 4,16,64,256,all rows",*(round(v,6) for v in totals))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Use assertions. Export requires the private v90 projection captures.")
    if sys.argv[1:]:
        save(156,"scales",list(capture()))
    check()
