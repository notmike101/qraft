"""Estimate extra Q8 product reuse if scale exponents could move to the codes for free."""
import sys

import numpy as np

from sharing159 import costs
from scales156 import B, SAMPLES, SAMPLES_ORDER, WIDTHS, digest, read, save, unique_count


def keys(scales):
    # Normalized binary significands group every signed power-of-two multiple.
    # Zero gets its own bucket. This is a count only, never an inference path.
    values = scales.view("<f2").astype(np.float32)
    assert np.isfinite(values).all()
    fraction,expo = np.frexp(values)
    assert np.array_equal(np.ldexp(fraction,expo).view("<u4"),values.view("<u4"))
    return np.abs(fraction).astype("<f2").view("<u2")


def capture(sharing):
    for ref,(_,_,pos,layer,n,m) in zip(read(B/"v90-compute.csv"),SAMPLES_ORDER,strict=True):
        raw = (SAMPLES/f"{pos}-{layer}-{n}-{m}.bin").read_bytes()
        assert digest(raw)==ref["sample_sha256"] and len(raw)==m*n*34//32+256*4*(n+m)
        scales = np.frombuffer(raw,dtype="<u2",count=m*n//32,offset=m*n).reshape(m,n//32)
        normalized = keys(scales)
        sharing.append(dict(token=pos,layer=layer,inputs=n,outputs=m,**costs(normalized)))
        for width in WIDTHS:
            yield dict(token=pos,layer=layer,inputs=n,outputs=m,rows=width,
                       distinct=unique_count(scales,width),normalized=unique_count(normalized,width))


def check():
    test = np.array([0,-0.,1,2,-4,0.5,1.5,3,2**-24,2**-23],dtype="<f2")
    assert np.unique(keys(test.view("<u2")),return_counts=True)[1].tolist()==[2,6,2]
    old = [r for r in read(B/"v156-scales.csv") if int(r["rows"]) in WIDTHS]
    new = read(B/"v182-significands.csv")
    assert len(new)==len(old)==36
    products = [r for r in read(B/"v179-packs.csv") if r["version"]=="147"]
    assert len(products)==9
    sharing = read(B/"v182-sharing.csv")
    assert len(sharing)==9
    prices = np.zeros(4)
    volume = 0
    totals = np.zeros((len(WIDTHS),2))
    for i,(ref,(phase,key,pos,layer,n,m)) in enumerate(zip(read(B/"v90-compute.csv"),SAMPLES_ORDER,strict=True)):
        samples = [r for r in products if int(r["inputs"])==n and int(r["outputs"])==m
                   and int(r["start_token"])<=pos]
        product = max(samples,key=lambda x:int(x["start_token"]))
        count = m*n//32
        last = count
        for j,width in enumerate(WIDTHS):
            k = i*len(WIDTHS)+j
            r = new[k]
            assert all(r[f]==old[k][f] for f in r if f!="normalized")
            assert [int(r[f]) for f in ("token","layer","inputs","outputs","rows")]==[pos,layer,n,m,width]
            exact,shared = int(r["distinct"]),int(r["normalized"])
            assert count//width<=shared<=min(exact,last)
            last = shared
            # 256 scale multiplies per warp per group. The control timings
            # weight issue counts without charging any data exchange.
            seconds = int(product["product_sole_ns"])/1e9
            totals[j] += seconds*256*np.array([count-exact,count-shared])/int(ref["inst"])
        row = sharing[i]
        assert [int(row[k]) for k in ("token","layer","inputs","outputs")]==[pos,layer,n,m]
        distinct,local,stores,loads,peak,active = [int(row[k]) for k in
            ("distinct","local","stores","loads","peak","active")]
        assert distinct==int(new[i*4+2]["normalized"])
        assert count-local==int(new[i*4]["normalized"])==distinct+loads
        assert active<=stores<=loads<=15*stores and active<=count//64 and peak<=32
        # Same optimistic eight-position accounting as v159.
        saved = (count-distinct)*8
        moves = 2*(loads+stores)
        barriers = 2*16*active
        prices += np.array([saved,saved-moves,saved-moves-barriers,saved-moves-barriers-count])*32*seconds/int(ref["inst"])
        volume += (loads+stores)*32*256*4*int(product["calls"])
    print("Shared TB",round(volume/1e12,4),"raw / moves / barriers / choices s",*prices.round(5))
    print("Rows, estimated exact / normalized / additional savings (s)")
    for width,(a,b) in zip(WIDTHS,totals,strict=True):
        print(width,round(a,6),round(b,6),round(b-a,6))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export requires the private v90 weights.")
    if sys.argv[1:]:
        sharing = []
        save(182,"significands",list(capture(sharing)))
        save(182,"sharing",sharing)
    check()
