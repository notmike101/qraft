"""Offline timing-independent cache experiment. Never write cache data to the engine."""
from pathlib import Path
import csv
import sys
import numpy as np
from demand21 import read
from demand23 import fixed
from expert13 import simulate, capacities


def replay(parts, capacity, prior, keep, decay, clock, credit):
    # All active experts remain live through the ENTIRE verified block,
    # including positions that may later be discarded. No future route is used.
    ranks=np.argsort(np.argsort(-prior,axis=1,kind="stable"),axis=1)
    resident=ranks<capacity[:,None]
    protected=ranks<keep
    assert np.all(capacity>=keep+64)
    state=np.float32(256.*prior)
    count=np.zeros((len(parts),40),dtype=np.int64)
    rates={w:float(np.float32(decay**(w if clock=="row" else 1))) for w in (1,2,3,4,6,8)}
    for phase,part in enumerate(parts):
        widths=part[:,0,:].sum(1)//8
        assert (part.sum(2)==widths[:,None]*8).all()
        for width,requests in zip(widths,part):
            active=requests>0
            # Match one CUDA FP32 fused multiply-add, including decay rounding.
            hits=requests if credit=="count" else active
            state=(state.astype(float)*rates[int(width)]+hits).astype(np.float32)
            missing=active & ~resident
            n=missing.sum(1)
            count[phase]+=n
            for layer in np.flatnonzero(n):
                can_drop=resident[layer] & ~protected[layer] & ~active[layer]
                score=np.where(can_drop,state[layer],np.inf)
                if n[layer]==1:
                    victims=[score.argmin()]
                else:
                    victims=np.argsort(score,kind="stable")[:n[layer]]
                assert np.all(can_drop[victims])
                resident[layer,victims]=False
                resident[layer]|=active[layer]
        assert np.all(resident.sum(1)==capacity) and np.all(resident[protected])
    return count


def sweep(name,parts,cap,cost,prior,control,agent=False):
    for keep in (96,16):
        for clock,decay in [("round",.999),("round",.995),("row",.99975),
                            ("row",.9995),("row",.999),("row",.998),("row",.996)]:
            for credit in ("count","once"):
                counts=replay(parts,cap,prior,keep,decay,clock,credit)
                if clock=="round" and decay==.999 and credit=="count":
                    if keep==96:
                        assert np.array_equal(counts,control)
                    else:
                        assert np.array_equal(counts,simulate(parts,cap,prior,keep))
                traffic=counts@cost
                known=traffic[::2].sum() if agent else 0
                yield [name,keep,clock,decay,credit,counts.sum(),known,traffic.sum()-known,traffic.sum()]


def main(dest):
    if not __debug__: raise RuntimeError("enable validation")
    seq,cap,cost,prior=fixed()
    ref=simulate(seq,cap,prior,96)
    agent,slots,weights,budget,observed,p,hist=read("agent21-demand")
    p=(p+.001*hist)/1.001
    counts=simulate(agent,slots,p,96)
    assert np.array_equal(capacities(p,weights,budget,160),slots)
    assert np.array_equal(counts[::2]+counts[1::2],observed)
    with Path(dest).open("x",newline="") as f:
        out=csv.writer(f,lineterminator="\n")
        out.writerow("workload keep clock decay credit misses input_bytes verify_bytes total_bytes".split())
        for args in [("fixed23",seq,cap,cost,prior,ref),
                     ("agent21",agent,slots,weights,p,counts,True)]:
            rows=[]
            for row in sweep(*args):
                out.writerow(row)
                f.flush()
                rows.append(row)
            for keep in (96,16):
                group=[r for r in rows if r[1]==keep]
                print("baseline",group[0],"min total",min(group,key=lambda r:r[-1]),
                      "min verify",min(group,key=lambda r:r[-2]),flush=True)


if __name__=="__main__": main(sys.argv[1])
