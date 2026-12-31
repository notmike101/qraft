"""Replay logical QSA pages. No trace or future demand is provided to live inference."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

import numpy as np

from compare259 import fields, records
from runs233 import ROOT, counters
from storage226 import save


def load(case,limit,*,protected=False):
    name=f"trace261-{case}-{limit}" if protected else f"trace260-{case}-{limit}"
    ref=f"{'long' if limit==192000 or case=='fixed' else 'base'}259-{case}-a"
    lines=records(name)
    reference=records(ref)
    keys=("prompt_ids ","generated_ids ","cached=","agent_done=","kv_misses=","bank_steps=","widths_123468 ")
    if protected:
        assert "kv_protect_hits=1" in lines
        keys=tuple(k for k in keys if k!="kv_misses=")
    assert [s for s in lines if s.startswith(keys)]==[s for s in reference if s.startswith(keys)]
    assert (ROOT/name/"out.txt").read_bytes()==(ROOT/ref/"out.txt").read_bytes()
    def args(label):
        info=json.loads((ROOT/label/"identity.json").read_text())
        assert info["code"]==0
        return [a for a in info["args"][1:] if not a.endswith("-inputs")]
    opts=args(name)
    for typ,ext in (("experts","routes"),("pages","pages")):
        i=opts.index("--audit-"+typ)
        assert Path(opts[i+1])==ROOT/(name+"-"+ext+".bin")
        del opts[i:i+2]
    assert opts==args(ref)
    assert f"paged_prompt_tokens={limit}" in lines and "age_on_append=1" in lines
    for a,b in zip(fields(lines,"run="),fields(reference,"run="),strict=True):
        for k in ("seed","eos","visible","rounds","proposals","accepted","rollbacks","fallbacks"):
            assert a[k]==b[k],k
    if case!="fixed":
        def session(label):
            turns=json.loads((ROOT/label/"agent.json").read_text())["turns"]
            return [(t["task"],t["passed"]) for t in turns]
        assert session(name)==session(ref)
        for i in range(4):
            assert (ROOT/name/f"answer-{i}.txt").read_bytes()==(ROOT/ref/f"answer-{i}.txt").read_bytes()
        def inputs(label):
            return {f.name:f.read_bytes() for f in (ROOT/(label+"-inputs")).glob("*.txt")}
        assert inputs(name)==inputs(ref)
    path=ROOT/(name+"-pages.bin")
    with path.open("rb") as f:
        def ints(n):
            return struct.unpack("<"+"i"*n,f.read(n*4))
        magic,version,runs,slots,prefix,first=ints(6)
        assert (magic,version,runs,slots,prefix,first)==(0x504B5634,2,6 if case=="fixed" else 4,12000,limit//4,2)
        cap,=ints(1)
        sizes=ints(8)
        assert sizes==(20000,10000,10000,10000,10000,11000,11000,14000)
        order=np.fromfile(f,"<i4",8*prefix).reshape(8,prefix)
        assert np.all(np.sort(order,axis=1)==np.arange(prefix))
        streams=[[] for _ in sizes]
        observed=[]
        for t in range(runs):
            positions,known,rounds=ints(3)
            assert positions==int(fields(lines,"bank_steps=")[t]["bank_steps"])
            assert rounds==int(fields(lines,"run=")[t]["rounds"])
            widths=np.fromfile(f,"u1",known+rounds)
            assert widths.sum()==positions and np.isin(widths,[1,2,3,4,6,8]).all()
            observed.append([])
            for l in range(8):
                observed[-1].append(ints(1)[0])
                pages=np.fromfile(f,"<u2",512*positions).reshape(positions,512)
                assert pages.max()<cap//4 and (np.diff(np.sort(pages,axis=1),axis=1)>0).all()
                batches=[]
                for block in np.split(pages,widths.cumsum()[:-1]):
                    keys=block[block<prefix]
                    # All hits protected before eviction. First occurrence
                    # defines insertion order for repeated misses.
                    keys=keys[np.sort(np.unique(keys,return_index=True)[1])]
                    batches.append((block.size,keys.astype(np.int32),block[block<prefix]))
                streams[l].append((known,batches))
            assert sum(observed[-1])==int(fields(lines,"kv_misses=")[t]["kv_misses"])
        assert not f.read(1)
    info=json.loads((ROOT/name/"identity.json").read_text())
    sample=counters(name)
    digest=dict(name=name,binary=info["sha256"],pages=sha256(path.read_bytes()).hexdigest(),
                output=sha256((ROOT/name/"out.txt").read_bytes()).hexdigest(),
                free_MiB=sample["min_sample_free_MiB"],available_GiB=sample["min_available_GiB"])
    return order,streams,sizes,np.array(observed),digest


def replay(rank,stream,capacity,retention):
    owner=rank[-capacity:].copy()
    slot=np.full(len(rank),-1,dtype=np.int32)
    slot[owner]=np.arange(capacity)
    last=np.full(capacity,-100000,dtype=np.int32)
    seen=np.zeros(len(rank),dtype=bool)
    cursor=0
    step=0
    scan=np.arange(4096,dtype=np.int32)
    results=[]
    for known,batches in stream:
        input_miss=verify_miss=reloaded=fallback=0
        for i,(count,keys,all_keys) in enumerate(batches):
            step+=1
            current=slot[keys]
            last[current[current>=0]]=step
            missing=keys[current<0]
            n=len(missing)
            if n:
                if i<known:
                    input_miss+=n
                else:
                    verify_miss+=n
                reloaded+=int(seen[missing].sum())
                ring=(cursor+scan[:count])%capacity
                # Only touch resident hits. Loading a page with no reuse
                # should never grant it an extra trip around the ring.
                if retention=="lru":
                    eligible=np.argsort(last,kind="stable")[:n]
                else:
                    upper=retention=="bound64"
                    age=64 if upper else retention
                    eligible=ring[last[ring]<step-age]
                    need=int((slot[all_keys]<0).sum()) if upper else n
                    if len(eligible)<need:
                        fallback+=1
                        eligible=ring[last[ring]<step]
                drop=eligible[:n]
                assert len(drop)==n and (last[drop]!=step).all()
                slot[owner[drop]]=-1
                owner[drop]=missing
                slot[missing]=drop
                last[drop]=step if retention=="lru" else -100000
                cursor=int(drop[-1]+1)%capacity
            seen[keys]=True
        results.append(dict(input_misses=input_miss,verify_misses=verify_miss,misses=input_miss+verify_miss,
                            repeat_misses=reloaded,fallback_batches=fallback))
    return results


def study(case,limit,check=False,upper=False):
    order,streams,sizes,actual,digest=load(case,limit)
    rows=[]
    for steps in ([0] if check else ["bound64"] if upper else [0,4,16,32,64,128,256,512,"lru"]):
        current=[]
        for l,(rank,stream,capacity) in enumerate(zip(order,streams,sizes,strict=True)):
            for t,r in enumerate(replay(rank,stream,capacity,steps)):
                if steps==0:
                    assert r["misses"]==actual[t,l],(l,t,r["misses"],actual[t,l])
                current.append(dict(case=case,paged=limit,protection=steps,layer=l+2,capacity=capacity,turn=t,**r))
        rows.extend(current)
        print(case,limit,steps,*[sum(r[k] for r in current) for k in
              ("misses","verify_misses","repeat_misses","fallback_batches")],flush=True)
    return rows,digest


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    case,limit,action=sys.argv[1:]
    assert action in ("check","export","bound")
    rows,digest=study(case,int(limit),action=="check",action=="bound")
    if action=="bound":
        save(f"benchmarks/v260-{case}-{limit}-bound.csv",rows)
    if action=="export":
        base=f"benchmarks/v260-{case}-{limit}"
        save(base+".csv",rows)
        save(base+"-audit.csv",[digest])
