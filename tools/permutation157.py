"""Test a fixed four-row permutation on v90 scales. Never permute reduction order."""
import sys

import numpy as np

from issue90 import SAMPLES_ORDER, SAMPLES
from opening58 import B, digest, read
from scales156 import unique_count
from tiles94 import save


def group(scales):
    """Keep each seed in original order. Greedily maximize exact within-group reuse."""
    m,k = scales.shape
    assert m%4==0
    ids = scales.astype(np.int32)+65536*np.arange(k,dtype=np.int32)
    _,inv = np.unique(ids,return_inverse=True)
    inv = inv.reshape(m,k)
    order = np.argsort(inv.ravel(),kind="stable")//k
    ends = np.cumsum(np.bincount(inv.ravel()))
    members = np.split(order,ends[:-1])
    used = np.zeros(m,dtype=bool)
    ranking = []
    for seed in range(m):
        if used[seed]:
            continue
        winners = set()
        score = np.zeros(m,dtype=np.int32)
        choice = seed
        for i in range(4):
            assert not used[choice]
            ranking.append(choice)
            used[choice] = True
            if i==3:
                break
            for key in inv[choice]:
                if key not in winners:
                    winners.add(key)
                    score[members[key]] += 1
            score[used] = -1
            choice = int(score.argmax())
    assert sorted(ranking)==list(range(m))
    return ranking


def capture():
    for trace,(_,_,pos,layer,n,m) in zip(read(B/"v90-compute.csv"),SAMPLES_ORDER,strict=True):
        raw = (SAMPLES/f"{pos}-{layer}-{n}-{m}.bin").read_bytes()
        assert digest(raw)==trace["sample_sha256"]
        scales = np.frombuffer(raw,dtype="<u2",count=m*n//32,offset=n*m).reshape(m,n//32)
        perm = group(scales)
        packed = scales[perm]
        assert np.array_equal(packed[np.argsort(perm)],scales)
        tile = packed.reshape(m//4,4,n//32)
        # First row always issues the multiply. Count how often each later
        # row can select one of the previous rounded vectors.
        hist = [int(np.any(tile[:,i:i+1]==tile[:,:i],axis=1).sum()) for i in range(1,4)]
        assert sum(hist)==scales.size-unique_count(packed,4)
        yield dict(token=pos,layer=layer,inputs=n,outputs=m,
                   original=scales.size-unique_count(scales,4),
                   row2=hist[0],row3=hist[1],row4=hist[2],
                   order_sha256=digest(np.asarray(perm,dtype="<u2").tobytes()))


def check():
    tiny = np.tile(np.arange(4,dtype=np.uint16)[:,None],(4,8))
    assert group(tiny)==[i+4*j for i in range(4) for j in range(4)]
    root = [r for r in read(B/"v156-scales.csv") if r["rows"]=="4"]
    trace = read(B/"v90-compute.csv")
    products = read(B/"v154-products.csv")
    seconds = np.zeros(3)
    for row,base,ref in zip(read(B/"v157-permutation.csv"),root,trace,strict=True):
        assert all(row[k]==base[k]==ref[k] for k in ("token","layer","inputs","outputs"))
        size = int(base["scale_words"])
        orig = int(row["original"])
        assert orig==size-int(base["distinct"])
        hist = [int(row[k]) for k in ("row2","row3","row4")]
        assert all(0<=v<=size//4 for v in hist)
        assert len(bytes.fromhex(row["order_sha256"]))==32
        # For each 32-position group, a warp processes four output rows and
        # sixteen activations. Test a minimal fixed price of one decision
        # instruction for each of the three later rows, no memory or scatter.
        saved = sum(hist)*16
        decisions = size//4*3
        versions = [16*orig,saved,saved-decisions]
        start = max(int(r["start_token"]) for r in products if int(r["start_token"])<=int(row["token"]))
        entry, = [r for r in products if int(r["start_token"])==start and
                  all(r[k]==row[k] for k in ("inputs","outputs"))]
        seconds += np.array(versions)*16*int(entry["elapsed_ns"])/1e9/int(ref["inst"])
        print(base["phase"],base["projection"],"reused %",round(100*sum(hist)/size,4),
              "saved multiplies / decisions",saved,decisions)
    print("Issue-only sensitivity s, original, permuted, after decision charge",*seconds.round(6))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export requires private v90 captures.")
    if sys.argv[1:]:
        save(157,"permutation",list(capture()))
    check()
