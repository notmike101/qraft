"""Replay measured verification demand with independent calibration and prefix statistics.

Never export test-route priors. The binary trace is only used offline for accounting.
"""
from pathlib import Path
import numpy as np
import csv
import struct
import re
import sys

if not __debug__:
    raise RuntimeError("Enable assertions")

P = Path("results")
S, E = 40, 256


def load(path):
    with path.open("rb") as f:
        seq, observed = [], []
        for run in range(6):
            rounds, = struct.unpack("<i", f.read(4))
            widths = np.frombuffer(f.read(rounds), np.uint8)
            assert np.isin(widths, (1,2,3,4,6,8)).all()
            n = int(widths.sum())
            pos = np.repeat(np.arange(rounds),widths.astype(int))
            wants = np.zeros((rounds,S,E),np.uint8)
            meta = []
            for l in range(S):
                meta.append(struct.unpack("<iii",f.read(12)))
                ids = np.frombuffer(f.read(8*n),np.uint8).reshape(n,8)
                assert (np.diff(np.sort(ids,axis=1),axis=1)!=0).all()
                np.add.at(wants[:,l,:],(pos[:,None],ids),1)
            assert np.all(wants.sum(axis=2)==widths[:,None]*8)
            seq.append(wants)
            observed.append(meta)
        assert not f.read(1)
    data=np.array(observed)
    assert (data[:,:,:2]==data[0,:,:2]).all()
    return seq,data[0,:,0],data[0,:,1],data[:,:,2]


def prefill():
    code = np.fromfile(P/"v4-answers/routing.bin",np.int32)
    assert code[0]==0x52545134 and code[1]==1
    p = code[3:].reshape(S,E)/(8.*code[2])
    with (P/"prefix-150000.bin").open("rb") as f:
        f.seek(-S*E*4-8,2)
        q = np.frombuffer(f.read(S*E*4),np.int32).reshape(S,E)/1200000.
    assert np.allclose(p.sum(1),1.) and np.allclose(q.sum(1),1.)
    return p,q


def capacities(prior, sizes, budget, minimum=192):
    order = np.argsort(-(prior/sizes[:,None]).ravel(),kind="stable")
    cap=np.full(S,minimum)
    left=budget-int(cap@sizes)
    seen=np.zeros(S,int)
    for l in order//E:
        seen[l]+=1
        if seen[l]>minimum and sizes[l]<=left:
            cap[l]+=1
            left-=sizes[l]
    assert (cap<=E).all() and 0<=left<sizes.max()
    return cap


def simulate(seq, cap, prior, protect=0, decay=.999, factor=256., lazy=0, host=11, lru=False, observe=None):
    # Always protect ALL active experts in this block. New entries cannot be evicted.
    rank=np.argsort(np.argsort(-prior,axis=1,kind="stable"),axis=1)
    loaded = cap.copy()
    loaded[:host] = np.maximum(protect,cap[:host]-lazy)
    slots=rank<loaded[:,None]
    permanent=rank<protect
    assert np.all(cap-protect>=64)
    heat=(prior*factor).astype(np.float32)
    faults = np.zeros((len(seq),S),int)
    total=0
    for r,stream in enumerate(seq):
        for w in stream:
            total+=1
            active=w>0
            if lru: heat[active]=total
            else: heat=(heat.astype(float)*float(np.float32(decay))+w).astype(np.float32)
            misses=(active & ~slots).sum(1)
            if observe is not None:
                observe(r, w, misses)
            for l in np.flatnonzero(misses):
                faults[r,l]+=misses[l]
                drop=misses[l]+loaded[l]-cap[l]
                if drop>0:
                    victims=np.where(slots[l] & ~active[l] & ~permanent[l],heat[l],np.inf)
                    picks=np.argsort(victims,kind="stable")[:drop]
                    assert np.isfinite(victims[picks]).all()
                    slots[l,picks]=False
                slots[l]|=active[l]
                loaded[l]=min(cap[l],loaded[l]+misses[l])
    return faults


def main(path):
    seq,actual,sizes,seen=load(path)
    prior,hist=prefill()
    log=(P/"v4-v12-dense-a/log.txt").read_text()
    budget=int(re.search(r"bank_init slots=\d+ bytes=(\d+)",log)[1])
    budget+=int(re.search(r"ranked_banks min=\d+ max=\d+ remaining=(\d+)",log)[1])
    assert int(re.search(r"host_layers=(\d+)",log)[1])==11
    cap=capacities(prior,sizes,budget)
    print("audit capacity",actual.min(),actual.max(),actual.sum(),"fresh capacity",cap.min(),cap.max(),cap.sum())
    assert np.array_equal(simulate(seq,actual,prior),seen)
    print("audit replay exactly matched",seen.sum(),"fills across",len(seq)*S,"stream/layer pairs")
    rows=list(csv.DictReader((P/"v4-v12-dense-a/timings.csv").open()))
    base=simulate(seq,cap,prior)
    print("replay",base.sum(1),"bytes",base@sizes)
    assert list(base.sum(1))==[int(r["misses"]) for r in rows] and list(base@sizes)==[int(r["link_bytes"]) for r in rows]
    use=np.array([stream.sum(0) for stream in seq])
    total=use.sum(0)
    print("logical routes",total.sum(),"unique selections in blocks",sum((s>0).sum() for s in seq))
    print("distinct active",np.count_nonzero(total),"first",np.count_nonzero(use[0]),"never used",np.count_nonzero(total==0))
    rank=np.argsort(np.argsort(-prior,axis=1,kind="stable"),axis=1)
    for n in (32,64,96,128,160,192,224):
        print("top",n,"calibrated coverage %",round(100*total[rank<n].sum()/total.sum(),3),"oracle coverage %",round(100*np.sort(total,axis=1)[:,-n:].sum()/total.sum(),3))
    print("initially resident but unused", ((rank<cap[:,None])&(total==0)).sum(),"first answer",((rank<cap[:,None])&(use[0]==0)).sum())
    print("placement  faults first_MB warm_MB cold_placement_MB total_MB")
    def report(label,signal=prior,c=cap,**kw):
        fills=simulate(seq,c,signal,**kw)
        costs=fills@sizes
        preload=np.maximum(kw.get("protect",0),c[:11]-kw.get("lazy",0))@sizes[:11]
        print(label,int(fills.sum()),*[round(x/1e6,3) for x in (costs[0],costs[1:].sum(),preload,preload+costs.sum())],flush=True)
    for k in (0,64,96,128):
        report("lock"+str(k),protect=k)
    for k in (8,16,32,64,96):
        report("defer"+str(k),protect=96,lazy=k)
    for d in (.85,.95,.98,.995,1.):
        report("decay"+str(d),protect=96,decay=d)
    report("lru",protect=96,lru=True)
    for weight in (1e-7,.0001,.001,.005,.01,.025,.05,.1,.25,1.):
        p=(prior+weight*hist)/(1+weight)
        report("prefix"+str(weight),p,capacities(p,sizes,budget),protect=96)
    # Offline space/traffic sensitivity. Smaller banks still execute every
    # requested route and keep at least 64 replaceable slots in each layer.
    p=(prior+.001*hist)/1.001
    print("smaller bank trials: freed bytes, misses, first demand bytes, warm demand bytes")
    for release in (0,128*2**20,256*2**20,512*2**20,1024*2**20,1671168000,2048*2**20,4096*2**20):
        minimum=min(192, int((budget-release)//sizes.sum()))
        assert minimum >= 160
        c=capacities(p,sizes,budget-release,minimum)
        fills=simulate(seq,c,p,protect=96)
        costs=fills@sizes
        print("shrink",int((cap-c)@sizes),int(fills.sum()),int(costs[0]),int(costs[1:].sum()))
    for n in (96,128,160,192):
        c=np.full_like(cap,n)
        keep=min(n-64,96)
        fills=simulate(seq,c,p,protect=keep)
        costs=fills@sizes
        print("fixed",n,"protect",keep,"freed",int((cap-c)@sizes),
              "misses",int(fills.sum()),"first",int(costs[0]),"warm",int(costs[1:].sum()))
    print("placement  faults first_MB warm_MB cold_placement_MB total_MB")
    for minimum in (160,176,200,208,216):
        report("floor"+str(minimum),prior,capacities(prior,sizes,budget,minimum),protect=96)
    for f in (0.,8.,32.,128.,1024.,4096.):
        report("seed"+str(f),protect=96,factor=f)


if __name__=="__main__":
    main(P/"v13-routes.bin" if len(sys.argv)<2 else Path(sys.argv[1]))
