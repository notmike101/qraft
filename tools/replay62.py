"""Replay proposal decisions against a private audit and export only counts."""
from collections import Counter
from pathlib import Path
import csv
import json
import subprocess
import sys

from choices62 import ROOT, REF, compare
from opening58 import B, WIDTHS, read, signatures

MODES = (0,1,2,3,4,5,6,8,9)
COST = (0,8,9.25,11.25,13,0,15.5,0,17.75)
TOOL = Path("build/ranks62/proposal_replay.exe")


def save(name, rows):
    with (B/f"v62-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def data(case,base=None):
    import numpy as np
    base = base or ROOT/("v62-audit-"+case)
    path = base/"proposals.bin"
    dt = np.dtype([("turn","<i4"),("pos","<i4"),("token","<i4"),("rank","<i4"),
                   ("top",[("value","<f4"),("id","<i4")],(7,16)),("hidden","<f4",(7,256)),
                   ("head","<u2",(7,2048))])
    assert dt.itemsize==36752
    with path.open("rb") as f:
        magic,version,turns,cap,rows = np.fromfile(f,"<i4",5)
        assert (magic,version,rows)==(0x51434831,1,26624)
        assert (turns,cap)==((4,1536) if case=="agent" else (6,512))
        table = np.fromfile(f,"<i4",rows)
        assert len(table)==rows and np.all(np.diff(table)>0)
        frames = np.fromfile(f,dt)
    assert path.stat().st_size==(5+rows)*4+dt.itemsize*len(frames)
    assert np.all(np.isfinite(frames["hidden"])) and np.all(np.isfinite(frames["top"]["value"]))
    assert not np.any((frames["head"] & 0x7f80)==0x7f80)
    assert not np.any(np.diff(np.sort(frames["top"]["id"],axis=2),axis=2)==0)
    expected = [list(map(int,line.split()[1:])) for line in signatures(ROOT/REF[case],"generated_ids ")]
    assert len(expected)==turns and sum(map(len,expected))==len(frames)
    audit = np.loadtxt(base/"draws.csv",delimiter=",",usecols=range(14))
    assert audit.shape==(len(frames),14)
    assert np.array_equal(audit[:,0],frames["turn"]) and np.array_equal(audit[:,1],frames["pos"])
    assert np.array_equal(audit[:,2]<0,frames["rank"]<0)
    for i,ids in enumerate(expected):
        group = frames[frames["turn"]==i]
        assert np.array_equal(group["token"],ids)
        assert np.array_equal(group["pos"],np.arange(len(ids)))
    return frames,audit,table,cap


def replay(case,alt=None,base=None):
    import numpy as np
    base = base or ROOT/("v62-audit-"+case)
    path = base/("proposals.bin" if alt is None else alt+".bin")
    first = base/("first.csv" if alt is None else alt+"-first.csv")
    pred = base/("pred.csv" if alt is None else alt+"-pred.csv")
    if not pred.exists() and not first.exists():
        with pred.open("xb") as out:
            subprocess.run([TOOL,path,first],stdout=out,check=True)
    head = np.loadtxt(first,delimiter=",",ndmin=2)
    raw = np.loadtxt(pred,delimiter=",",ndmin=2).reshape(len(head),len(MODES),17)
    assert np.array_equal(raw[0,:,2],MODES)
    assert np.all(raw[:,:,2]==np.array(MODES)) and np.all(raw[:,:,:2]==head[:,None,:2])
    assert head.shape==(len(raw),41) and np.all(np.isfinite(raw))
    return head,raw


def choices(case,alt=None,base=None):
    import numpy as np
    frames,audit,table,cap = data(case,base)
    head,raw = replay(case,alt,base)
    assert np.array_equal(head[:,:2],audit[:,:2])
    if alt is None:
        assert np.allclose(raw[:,0,4::2],audit[:,5:12],atol=1.e-14,rtol=1.e-14)
    nxt = np.full((len(frames),7),-1,dtype=np.int32)
    for d in range(1,8):
        nxt[:-d,d-1] = np.where(frames["turn"][d:]==frames["turn"][:-d],frames["token"][d:],-1)
    hit = np.cumprod(raw[:,:,3::2]==nxt[:,None,:],axis=-1).sum(axis=-1)
    if alt is None:
        assert np.array_equal(hit[:,0],audit[:,3])
    return frames,audit,table,cap,head,raw,hit,nxt


def coverage(case,pack):
    import numpy as np
    frames,audit,table,cap,head,raw,hit,nxt = pack
    rank1 = head[:,9::2].astype(int)==nxt[:,0:1]
    rank = np.where(rank1.any(axis=1),rank1.argmax(axis=1)+1,0)
    avail = np.isin(nxt[:,0],table)
    assert np.all(avail[rank>0])
    ranks = np.roll(frames["rank"],-1)
    assert np.array_equal(rank==1,hit[:,0]>0)
    for turn in range(int(frames[-1]["turn"])+1):
        include = (frames["turn"]==turn) & (nxt[:,0]>=0)
        for group in ("all","leader","other","fallback"):
            mask = include & {"all":True,"leader":ranks==0,"other":ranks>0,"fallback":ranks<0}[group]
            def count(cond):
                return int((mask & cond).sum())
            yield dict(case=case,turn=turn,group=group,positions=int(mask.sum()),
                       absent=count(~avail),outside16=count(avail & (rank==0)),leader=count(rank==1),
                       second=count(rank==2),third_to_fifth=count((rank>=3)&(rank<=5)),rest=count(rank>=6),
                       coupled=count(hit[:,3]>0),corrected=count((hit[:,3]>0)&(rank!=1)),
                       lost=count((hit[:,3]==0)&(rank==1)))


def schedule(confidence,draws,rate,weight):
    import numpy as np
    chance = ((1-weight)*confidence + weight*(draws<confidence))*np.sqrt(confidence)
    expected = 1+np.cumsum(np.cumprod(chance,axis=1),axis=1)
    utility = np.column_stack((np.ones(len(expected)),expected))
    utility -= np.array(COST[1:])*rate/1000
    utility[:,[4,6]] = -np.inf
    return 1+utility.argmax(axis=1)


def screen(case,pack,extension=False):
    import numpy as np
    frames,audit,table,cap,head,raw,hit,nxt = pack
    prices = [r for r in read(B/"v61-rounds.csv") if r["label"]==REF[case]]
    cost = {(int(r["run"]),int(r["width"])):float(r["total_ms"])/int(r["rounds"]) for r in prices}
    target = {(int(r["run"]),int(r["width"])):int(r["rounds"]) for r in prices}
    # Match the decision on every occupied anchor, before advancing by its realized agreement.
    base = schedule(raw[:,0,4::2],head[:,2:9],250,0)
    for k,mode in enumerate(MODES[:1] if extension else MODES):
        for weight in ((.5,) if extension else (0,.5)):
            for rate in ((250,) if extension else (175,200,225,250)):
                active = schedule(raw[:,k,4::2],head[:,2:9],rate,weight)
                for turn in range(int(frames[-1]["turn"])+1):
                    idx = np.flatnonzero(frames["turn"]==turn)
                    visits,depths = Counter(),Counter()
                    start = idx[0]
                    end = len(idx)-int(len(idx)==cap)
                    pos = trials = accepted = 0
                    while pos<end:
                        i = start+pos
                        switch = trials>=16 and pos*2<trials*5
                        w = int(active[i] if switch else base[i]) if pos+8<=cap else 1
                        n = min(w,1+int(hit[i,k if switch else 0]))
                        if not extension and (mode,weight,rate)==(0,.5,250):
                            assert (w,n)==tuple(audit[i,12:14])
                        trials += 1
                        visits[w] += 1
                        depths[n-1] += 1
                        accepted += n-1
                        pos += n
                    assert end<=pos<=len(idx)
                    if not extension and (mode,weight,rate)==(0,.5,250):
                        assert all(visits[w]==target.get((turn,w),0) for w in WIDTHS)
                    ms = sum(cost[turn,w]*count for w,count in visits.items())
                    yield dict(case=case,turn=turn,mode=mode,weight_pct=int(weight*100),rate=rate,
                               visible=len(idx),rounds=trials,proposed=sum((w-1)*v for w,v in visits.items()),
                               accepted=accepted,estimated_ms=round(ms,6),**{f"w{w}":visits[w] for w in WIDTHS},
                               **{f"depth{d}":depths[d] for d in range(8)})


SHAPES = (26624,28672,32768,40960,53248,248320)


def expanded(case,base,n):
    import numpy as np
    if n==26624:
        pack = base
    else:
        frames,audit,original,cap,head,_,_,nxt = base
        name = "extend"+str(n)
        path = ROOT/("v62-audit-"+case)/(name+".bin")
        with path.open("rb") as f:
            meta = np.fromfile(f,"<i4",5)
            assert meta[-1]==n
            ids = np.fromfile(f,"<i4",n)
            expected = np.sort(np.r_[original, np.setdiff1d(np.arange(248320),original)[:n-len(original)]])
            assert np.array_equal(ids,expected)
            other = np.fromfile(f,frames.dtype)
        for k in ("turn","pos","token","rank","hidden","head"):
            assert np.array_equal(other[k],frames[k])
        assert np.all(np.isin(other["top"]["id"],ids))
        assert np.all(other["top"]["value"][:,:,0]>=frames["top"]["value"][:,:,0])
        h,raw = replay(case,name)
        assert np.array_equal(h[:,:9],head[:,:9])
        hit = np.cumprod(raw[:,:,3::2]==nxt[:,None,:],axis=-1).sum(axis=-1)
        pack = (other,audit,ids,cap,h,raw,hit,nxt)
    frames,audit,ids,cap,h,raw,hit,nxt = pack
    for row in screen(case,pack,True):
        mask = (frames["turn"]==row["turn"]) & (nxt[:,0]>=0)
        original = base[6][:,0]>0
        active = hit[:,0]>0
        missing = ~np.isin(nxt[:,0],ids)
        yield dict(rows=n,extra_head_bytes=(n-26624)*4096,missing=int((missing & mask).sum()),
                   matches=int((mask & active).sum()),recovered=int((mask & ~original & active).sum()),
                   lost=int((mask & original & ~active).sum()),**row)


def tail_inputs(case, pack, base=None):
    """Score old masked rows using only the new anchor. Charge actual v61 width times."""
    import numpy as np
    f, audit, _, cap, head, raw, hit, nxt = pack
    path = (base or ROOT/("v62-audit-"+case))/"reuse.csv"
    if not path.exists():
        with path.open("xb") as out:
            subprocess.run([TOOL,path.parent/"proposals.bin","reuse"],stdout=out,check=True)
    stale = np.loadtxt(path,delimiter=",")
    starts = np.flatnonzero(f["pos"]==0)
    ix = starts[stale[:,0].astype(int)]+stale[:,1].astype(int)
    gap = stale[:,2].astype(int)
    assert np.all((gap>=1)&(gap<7))
    assert np.all(f["turn"][ix]==f["turn"][ix+gap])
    assert np.all(f["pos"][ix]==stale[:,1])
    assert len(np.unique(ix*7+gap))==len(stale)==6*len(f)-21*len(starts)
    planned = np.zeros((len(f),7),int)
    matches = np.zeros_like(planned)
    planned[ix,gap] = schedule(stale[:,4::2],head[ix+gap,2:9],250,.5)
    # Widths five and seven are disabled, so round down if the best
    # supported batch would overrun the usable rows in the old draft.
    for w in reversed(WIDTHS):
        use = (planned[ix,gap]>8-gap) & (w<=8-gap)
        planned[ix[use],gap[use]] = w
    assert np.all(planned[ix,gap]<=8-gap)
    matches[ix,gap] = np.cumprod((stale[:,3::2]==nxt[ix+gap]) &
                                 (stale[:,3::2]>=0),axis=1).sum(axis=1)
    normal = schedule(raw[:,0,4::2],head[:,2:9],250,0)
    active = schedule(raw[:,0,4::2],head[:,2:9],250,.5)
    return starts, normal, active, planned, matches


def tail_plans(case,pack):
    f,audit,_,cap,head,raw,hit,nxt = pack
    starts,normal,active,planned,matches = tail_inputs(case,pack)
    prices = [s for s in read(B/"v61-rounds.csv") if s["label"]==REF[case]]
    cost = {(int(s["run"]),int(s["width"])):float(s["total_ms"])/int(s["rounds"]) for s in prices}
    for policy in ("control","reuse","scalar","mass","guard"):
        for chain in ((True,) if policy=="control" else (False,True)):
            for t,first in enumerate(starts):
                size = int((starts[t+1] if t+1<len(starts) else len(f))-first)
                end = size-int(size==cap)
                pos = rounds = skips = proposed = accepted = 0
                last = -8
                ms = 0.
                while pos<end:
                    i = first+pos
                    switch = rounds>=16 and pos*2<rounds*5
                    bypass = False
                    if switch and pos+8<=cap and 1<=i-last<7:
                        w = int(planned[last,i-last])
                        assert w>0
                        mass = 0<=audit[i,2]<.75
                        bypass = (policy=="reuse" or
                                  (w==1 and (policy=="scalar" or
                                   (mass and (policy=="mass" or (policy=="guard" and head[i,2]>.5))))))
                    if bypass:
                        m = matches[last,i-last]
                        skips += 1
                        if not chain:
                            last = -8
                    else:
                        w = int(active[i] if switch else normal[i]) if pos+8<=cap else 1
                        m = hit[i,0]
                        last = i
                    # Only now use agreement with the reference as the verification outcome.
                    n = min(w,m+1)
                    ms += cost[t,w] - (1.25 if bypass else 0)
                    proposed += w-1
                    accepted += n-1
                    rounds += 1
                    pos += n
                assert pos==end
                yield dict(case=case,turn=t,policy=policy,chain=int(chain),skips=skips,
                           rounds=rounds,proposed=proposed,accepted=accepted,estimated_ms=round(ms,6))


TABLE_SHA = "9a37e18ca0d52a89f9afd59c177720c13a47416d4c67f0c3f7ff76deeb7ced25"
AUDIT_SHA = "454e8aefcf35f5d4c2f4c2007ca112ea1ab05fee913413963a3b66b50bb21cab"
PROFILE = (26624,32768,248320)


def table_hash(base):
    from opening58 import digest
    meta = json.loads(base.with_suffix(".hash").read_text(encoding="utf-8-sig"))
    assert digest(Path(meta["Path"]).read_bytes())==meta["Hash"].lower()==TABLE_SHA


def counters():
    from zip60 import COUNTERS
    for n in PROFILE:
        base = Path(f"profiles/v62-table-{n}")
        table_hash(base)
        assert json.loads(base.with_suffix(".args").read_text(encoding="utf-8-sig"))==[
            "results/v62-audit-agent",str(n)]
        units,*rows = read(Path(str(base)+"-raw.csv"))
        assert units["gpu__time_duration.sum"]=="ns"
        assert len(set(r["Process ID"] for r in rows))==1
        for stage,r in zip(("draftTile","shortlist","mergeRuns"),rows,strict=True):
            assert stage in r["Kernel Name"] and r["CC"]=="8.6"
            yield dict(rows=n,kernel=stage,grid=r["Grid Size"],block=r["Block Size"],
                       **{k:r[name].replace(",","") for k,name in COUNTERS.items()})


def timeline():
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect("file:profiles/v61-session.sqlite?mode=ro",uri=True)) as db:
        spans,ms = db.execute("SELECT count(*),sum(end-start)/1e6 FROM NVTX_EVENTS WHERE text='draft'").fetchone()
        yield dict(stage="draft range",grid_x="",grid_y="",block_x="",calls=spans,ms=ms)
        for kernel,x,y,threads,n,total in db.execute("""
                SELECT s.value,k.gridX,k.gridY,k.blockX,count(*),sum(k.end-k.start)/1e6
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
                WHERE s.value IN ('draftTile','shortlist','mergeRuns','windowDots','windowValues')
                GROUP BY 1,2,3,4 ORDER BY 1,2,3,4"""):
            yield dict(stage=kernel,grid_x=x,grid_y=y,block_x=threads,calls=n,ms=total)


def export():
    from opening58 import process
    counts,plans,tails,timings,extensions = [],[],[],[],[]
    for case in REF:
        compare(case)
        _,meta = process("v62-audit-"+case)
        assert meta["sha256"]==AUDIT_SHA
        pack = choices(case)
        counts.extend(coverage(case,pack))
        plans.extend(screen(case,pack))
        tails.extend(tail_plans(case,pack))
        base = ROOT/f"v62-table-{case}"
        table_hash(base)
        assert base.with_suffix(".log").read_text().splitlines()==[
            f"rows={n} frames={len(pack[0])} original={int(n==26624)}" for n in SHAPES]
        timings.extend(dict(case=case,**r) for r in read(base.with_suffix(".csv")))
        for n in SHAPES:
            extensions.extend(expanded(case,pack,n))
    for name,rows in (("coverage",counts),("plans",plans),("tails",tails),("table",timings),
                      ("extensions",extensions),("compute",list(counters())),("draft",list(timeline()))):
        save(name,rows)


def check():
    from statistics import median
    counts,plans,tails,timings,extensions,metrics,stages = [
        read(B/f"v62-{name}.csv") for name in ("coverage","plans","tails","table","extensions","compute","draft")]
    assert len(metrics)==9 and len(stages)==10 and int(stages[0]["calls"])==2352
    assert len(counts)==40 and len(plans)==720 and len(extensions)==60
    assert len(timings)==120 and len(tails)==90
    for n in PROFILE:
        tile,short,merge = [r for r in metrics if int(r["rows"])==n]
        assert [r["kernel"] for r in (tile,short,merge)]==["draftTile","shortlist","mergeRuns"]
        assert int(tile["dram_read"])>=n*4096 and int(tile["local_ld"])==0
        assert tile["grid"]==f"({n//16}, 1, 1)" and short["grid"]==f"({n//256}, 7, 1)"
        assert 90<float(tile["dram_pct"])<=100
    for case,ref in REF.items():
        frozen = [r for r in read(B/"v61-trials.csv") if r["label"]==ref]
        def pick(table,**attrs):
            return [r for r in table if r["case"]==case and all(r[k]==str(v) for k,v in attrs.items())]
        def total(rows,key):
            return sum(int(r[key]) for r in rows)
        def elapsed(rows):
            return sum(float(r["estimated_ms"]) for r in rows)
        cover = pick(counts,group="all")
        assert total(cover,"positions")==total(frozen,"visible")-len(frozen)
        for row in pick(counts):
            assert int(row["positions"])==sum(int(row[k]) for k in
                ("absent","outside16","leader","second","third_to_fifth","rest"))
            assert int(row["coupled"])==int(row["leader"])+int(row["corrected"])-int(row["lost"])
        for i,row in enumerate(cover):
            parts = [r for r in pick(counts,turn=i) if r["group"]!="all"]
            assert len(parts)==3 and int(row["positions"])==int(frozen[i]["visible"])-1
            for key in list(row)[3:]:
                assert total(parts,key)==int(row[key])
        print(case,"positions absent outside16 leader second third-fifth later coupled recovered lost",
              *(total(cover,key) for key in list(cover[0])[3:]))
        control = pick(plans,mode=0,weight_pct=50,rate=250)
        for row in pick(plans)+pick(extensions)+pick(tails):
            old = frozen[int(row["turn"])]
            assert int(row["accepted"])+int(row["rounds"])==int(old["visible"])-1+int(old["eos"])
            assert 0<=int(row["accepted"])<=int(row["proposed"]) and float(row["estimated_ms"])>0
            if "w1" in row:
                assert sum(int(row[f"w{w}"]) for w in WIDTHS)==int(row["rounds"])
                assert sum(int(row[f"w{w}"])*(w-1) for w in WIDTHS)==int(row["proposed"])
                assert sum(int(row[f"depth{d}"])*d for d in range(8))==int(row["accepted"])
                assert sum(int(row[f"depth{d}"]) for d in range(8))==int(row["rounds"])
        for old,plan,tail in zip(frozen,control,pick(tails,policy="control"),strict=True):
            assert all(plan[k]==tail[k]==old[k] for k in ("rounds","accepted"))
            assert plan["proposed"]==tail["proposed"]==old["proposals"]
            assert abs(float(plan["estimated_ms"])-float(tail["estimated_ms"]))<.00001
        for mode in MODES:
            scans = [pick(plans,mode=mode,weight_pct=w,rate=r) for w in (0,50) for r in (175,200,225,250)]
            assert all(len(rows)==len(frozen) for rows in scans)
            print("mode",mode,"delta at .5/250 and best estimate ms",
                  *(round(v-elapsed(control),3) for v in (elapsed(scans[-1]),min(map(elapsed,scans)))))
        for i in range(10):
            assert [int(r["rows"]) for r in pick(timings,**{"pass":i})]==list(SHAPES[::(-1 if i%2 else 1)])
        us = {n:median(float(r["us"]) for r in pick(timings,rows=n)) for n in SHAPES}
        for n in SHAPES:
            rows = pick(extensions,rows=n)
            assert len(rows)==len(frozen)
            assert total(rows,"matches")==total(cover,"leader")+total(rows,"recovered")-total(rows,"lost")
            if n==26624:
                assert elapsed(rows)==elapsed(control) and total(rows,"missing")==total(cover,"absent")
            if n==248320:
                assert not total(rows,"missing")
            # Upper bound on extra head calls. Some capped tails need no proposer.
            adjusted = elapsed(rows)+(us[n]-us[26624])*total(rows,"rounds")/1000
            print(n,"us, matches, recovered, lost, rounds, adjusted ms",round(us[n],3),
                  *(total(rows,k) for k in ("matches","recovered","lost","rounds")),round(adjusted,2))
        for policy in ("control","reuse","scalar","mass","guard"):
            rows = pick(tails,policy=policy,chain=1)
            assert len(rows)==len(frozen)
            print(policy,"chained skips, rounds, model ms",total(rows,"skips"),total(rows,"rounds"),round(elapsed(rows),3))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        export()
    else:
        assert len(sys.argv)==1
    check()
