"""Offline expert accounting for a growing session. Never export observed routes as priors."""
from pathlib import Path
import json
import re
import struct
import sys

import numpy as np
from compare16 import process
from expert13 import simulate, capacities, S, E

ROOT=Path("results")


def read(name):
    root,meta=process(name)
    args=meta["args"]
    path=Path(args[args.index("--audit-experts")+1])
    assert path==ROOT/(name+"-routes.bin")
    log=(root/"log.txt").read_text()
    session=json.loads((root/"agent.json").read_text())
    return read_routes(path,log,session)


def read_routes(path,log,session,*,protected=96,ordered=None):
    """Parse a private route capture and check it against a completed timed session."""
    meta=[]
    chunks=[]
    with path.open("rb") as f:
        def ints(n):
            return struct.unpack("<"+"i"*n,f.read(4*n))
        magic,version,prefix,runs,keep=ints(5)
        assert (magic,version,prefix,runs,keep)==(0x41515434,1,session["input_tokens"],4,protected)
        freq=np.array(ints(S*E)).reshape(S,E)
        assert (freq>=0).all() and (freq<=prefix).all()
        assert np.all(freq.sum(1)==prefix*8),freq.sum(1)
        for turn in session["turns"]:
            i,known,generated,count=ints(4)
            assert i==turn["turn"] and count==known+generated and generated==turn["rounds"]
            widths=np.frombuffer(f.read(count),np.uint8)
            assert np.isin(widths,(1,2,3,4,6,8)).all()
            if ordered is not None:
                ordered.update(struct.pack("<4i",i,known,generated,count))
                ordered.update(widths)
            if i:
                assert int(sum(widths[:known].tolist()))==turn["input"]-turn["cached"]
            else: assert not known
            assert int(widths[known:].sum())==turn["proposed"]+generated
            n=int(widths.sum())
            assert 0<n<=4096
            pos=np.repeat(np.arange(count),widths.astype(int))
            wants=np.zeros((count,S,E),np.uint8)
            observed=[]
            for l in range(S):
                observed.append(ints(3))
                ids=np.frombuffer(f.read(8*n),np.uint8).reshape(n,8)
                if ordered is not None:
                    ordered.update(ids)
                assert np.all(np.diff(np.sort(ids,axis=1),axis=1)!=0)
                np.add.at(wants[:,l,:],(pos[:,None],ids),1)
            assert np.all(wants.sum(2)==widths[:,None]*8)
            chunks.extend([wants[:known],wants[known:]])
            meta.append(observed)
        assert not f.read(1)
    meta=np.asarray(meta)
    assert (meta[:,:,:2]==meta[0,:,:2]).all()
    cap,cost=meta[0,:,:2].T
    assert cap.sum()==session["expert_capacity"]
    assert (meta[:,:,2].sum(1)==[t["misses"] for t in session["turns"]]).all()
    assert (meta[:,:,2]@cost==[t["expert_bytes"] for t in session["turns"]]).all()
    budget=int(re.search(r"bank_init slots=\d+ bytes=(\d+)",log)[1])
    assert budget==cap@cost
    budget+=int(re.search(r"ranked_banks min=\d+ max=\d+ remaining=(\d+)",log)[1])
    data=np.fromfile(ROOT/"v4-answers/routing.bin",np.int32)
    assert data[0]==0x52545134 and data[1]==1
    prior=data[3:].reshape(S,E)/(8.*data[2])
    return chunks,cap,cost,budget,meta[:,:,2],prior,freq/(8.*prefix)


def farthest(seq,cap,prior,protect):
    """Oracle comparison only, using the same initial slots and protected experts.

    Future accesses may affect victim choice. They never affect live cache
    placement, routing, proposal selection or benchmark token production.
    """
    ranks=np.argsort(np.argsort(-prior,axis=1,kind="stable"),axis=1)
    resident=ranks<cap[:,None]
    locked=ranks<protect
    count=sum(map(len,seq))
    assert count<65534 and np.all(cap-protect>=64)
    next_seen=np.full((S,E),count,dtype=np.uint16)
    future=np.empty((count,S,E),dtype=np.uint16)
    step=count
    for part in reversed(seq):
        for demand in reversed(part):
            step-=1
            future[step]=next_seen
            next_seen[demand>0]=step
    assert step==0
    misses=np.zeros((len(seq),S),dtype=np.int64)
    for i,part in enumerate(seq):
        for demand in part:
            active=demand>0
            n=(active & ~resident).sum(1)
            misses[i]+=n
            if n.any():
                for l in np.flatnonzero(n):
                    free=np.flatnonzero(resident[l] & ~active[l] & ~locked[l])
                    assert len(free)>=n[l]
                    evict=free[np.argsort(future[step,l,free],kind="stable")[-n[l]:]]
                    resident[l,evict]=False
                resident |= active
            step+=1
    assert step==count and np.array_equal(resident.sum(1),cap)
    assert np.all(resident[locked])
    return misses


def main(name):
    seq,actual,cost,budget,observed,prior,hist=read(name)
    ref=(prior+.001*hist)/1.001
    assert np.array_equal(actual,capacities(ref,cost,budget,160))
    counts=simulate(seq,actual,ref,96)
    assert np.array_equal(counts[::2]+counts[1::2],observed)
    print("Exact match for all 160 turn/layer miss counts and slot capacities. Fills",counts.sum())
    for turn in range(4):
        for part in (0,1):
            i=turn*2+part
            print(turn,"verify" if part else "input",len(seq[i]),"blocks",
                  int(counts[i].sum()),"fills",int(counts[i]@cost),"bytes")
    base=counts@cost
    oracle=farthest(seq,actual,ref,96)
    assert np.all(oracle.sum(0)<=observed.sum(0))
    rank=np.argsort(np.argsort(-ref,axis=1,kind="stable"),axis=1)
    seen=np.logical_or.reduce([np.any(s>0,axis=0) for s in seq])
    mandatory=(seen & (rank>=actual[:,None])).sum(1)
    assert (mandatory<=oracle.sum(0)).all()
    print("Initially absent distinct demand",int(mandatory.sum()),int(mandatory@cost),"bytes")
    print("Farthest next use diagnostic only",int(oracle.sum()),int(oracle.sum(0)@cost),"bytes")
    print("Policy replay, logical GB, same byte budget, no inference timings")
    print("weight protected decay factor slots input verify total delta_pct")
    trials=[(.001,96,.999,256.)]
    trials.extend((p,96,.999,256.) for p in (0,.01,.05,.10,.25,.50,1))
    trials.extend((.001,k,.999,256.) for k in (0,16,32,64,80))
    trials.extend((.001,96,d,256.) for d in (.98,.99,.995,.997,.9995,1.))
    trials.extend((.001,96,.999,f) for f in (0.,32.,128.,512.,1024.))
    for weight,keep,decay,factor in trials:
        p=(prior+weight*hist)/(1+weight)
        slots=capacities(p,cost,budget,160)
        spent=simulate(seq,slots,p,keep,decay,factor)@cost
        print(weight,keep,decay,factor,slots.sum(),round(spent[::2].sum()/1e9,4),
              round(spent[1::2].sum()/1e9,4),round(spent.sum()/1e9,4),
              round(100*(spent.sum()/base.sum()-1),2),flush=True)


if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    main(sys.argv[1])
