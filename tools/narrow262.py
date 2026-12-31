"""Extract real, ordered narrow panels for standalone replay, never inference."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from statistics import median

import numpy as np

from demand21 import read_routes
from expert13 import load
from storage226 import save

ROOT=Path("results")


def extract(seed):
    panels=[]
    metadata=[]
    for case,limit in (("fixed",150000),("cache",192000)):
        root=ROOT/f"trace260-{case}-{limit}"
        path=root.with_name(root.name+"-routes.bin")
        fixed=case=="fixed"
        if fixed:
            seq=load(path)[0]
        else:
            session=json.loads((root/"agent.json").read_text())
            seq=read_routes(path,(root/"log.txt").read_text(),session,protected=0)[0][1::2]
        with path.open("rb") as f:
            if not fixed:
                f.seek(4*(5+40*256))
            spans={2:[],3:[]}
            for turn,wants in enumerate(seq):
                if fixed:
                    count,=np.fromfile(f,"<i4",1)
                    known=0
                else:
                    i,known,n,count=np.fromfile(f,"<i4",4)
                    assert i==turn and n==len(wants)
                widths=np.fromfile(f,"u1",count)
                assert np.array_equal(widths[known:]*8,wants[:,0].sum(1))
                ids=[]
                for layer in range(40):
                    f.read(12)
                    ids.append(np.fromfile(f,"u1",int(widths.sum())*8).reshape(-1,8))
                offset=0
                for j,b in enumerate(widths.tolist()):
                    if j>=known and b in spans:
                        spans[b].append((turn,j-known,np.array([x[offset:offset+b].ravel() for x in ids])))
                    offset+=b
            assert not f.read(1)
        for b,pool in spans.items():
            # Four disjoint strata across generation rounds. Ignore append batches.
            for part in np.array_split(np.arange(len(pool)),4):
                index=int(part[(len(part)*(1 if seed==262 else 3))//4])
                turn,j,ids=pool[index]
                out=np.full((40,48),-1,dtype="<i4")
                out[:,:8*b]=ids
                for layer,row in enumerate(ids):
                    seen=np.bincount(row,minlength=256)
                    assert np.array_equal(seen,seq[turn][j,layer]) and seen.max()<=b
                    for e in np.flatnonzero(seen):
                        group=np.flatnonzero(row==e)
                        out[layer,24+group[0]]=group[0] if group.size==1 else (
                            group[1]+(0x10100*group[2] if group.size==3 else 0))
                panels.append(out)
                freq=np.bincount(seq[turn][j].ravel(),minlength=4)
                metadata.append(dict(seed=seed,case=case,width=b,turn=turn,round=j,
                                     singles=freq[1],pairs=freq[2],triples=freq[3],
                                     source_sha256=sha256(path.read_bytes()).hexdigest()))
    assert len(panels)==16 and seed in (262,263)
    data=np.stack(panels).tobytes()
    with (ROOT/f"panels262-{seed}.bin").open("xb") as f:
        f.write(data)
    for row in metadata:
        row["panels_sha256"]=sha256(data).hexdigest()
    return metadata


def report():
    exe=sha256(Path("build/q5m262/narrow_down.exe").read_bytes()).hexdigest()
    timings=[]
    comparisons=[]
    for seed in (262,263):
        raw=ROOT/f"narrow262-{seed}.csv"
        with raw.open() as f:
            samples=list(csv.DictReader(f))
        assert len(samples)==240
        for r in samples:
            assert int(r["free_bytes"])>=640*2**20 and float(r["us"])>0
            timings.append(dict(seed=seed,**r,exe_sha256=exe))
        for c,case in enumerate(("fixed","cache")):
            with open(f"benchmarks/v258-{case}.csv") as f:
                down=[r for r in csv.DictReader(f) if "panelDown" in r["kernel"]]
            for b in (2,3):
                row,=[r for r in down if int(r["grid_y"])==b*8+1]
                for parity in (0,1):
                    def times(arm):
                        x=[float(r["us"]) for r in samples if int(r["case_id"])==c and
                           int(r["width"])==b and int(r["arm"])==arm and int(r["pass"])%2==parity]
                        assert len(x)==6
                        return median(x)
                    for a in range(1,5):
                        base,trial=times(0),times(a)
                        comparisons.append(dict(seed=seed,case=case,width=b,reverse=parity,arm=a,
                            base_us=base,trial_us=trial,delta_pct=100*(trial/base-1),
                            profile_calls=row["calls"],profile_exclusive_ns=row["alone_ns"],
                            estimated_saved_ms=(1-trial/base)*int(row["alone_ns"])/1e6))
    for b in (2,3):
        for a in range(1,5):
            ds=[r["delta_pct"] for r in comparisons if r["width"]==b and r["arm"]==a]
            print(b,a,*(round(x,3) for x in [min(ds),median(ds),max(ds)]),sum(v<0 for v in ds))
    save("benchmarks/v262-events.csv",timings)
    save("benchmarks/v262-orders.csv",comparisons)


def profile():
    import re
    resources=[]
    for kernel,regs,stack in re.findall(
            r"Function (_Z9panelDownILi14\w+):\s+REG:(\d+) STACK:(\d+)",
            (ROOT/"v262-resource.txt").read_text()):
        _,k,_,group,_,_,triple,_=[int(v.replace("n","-")) for v in re.findall(r"Li(n?\d+)E",kernel)]
        arm=0 if triple in (0,2) else k-4
        resources.append(dict(width=2 if group==2 else 3,arm=arm,blocks=k,registers=regs,
                              stack=stack,symbol=kernel))
    assert len(set((r["width"],r["arm"]) for r in resources))==10
    metrics="""launch__registers_per_thread sm__warps_active.avg.pct_of_peak_sustained_active
             dram__bytes_read.sum smsp__inst_executed.sum gpu__time_duration.sum
             l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum
             smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct""".split()
    rows=[]
    for arm,suffix in ((1,"-five"),(2,"-raw")):
        with (ROOT/f"ncu262{suffix}.csv").open() as f:
            units,*samples=csv.DictReader(f)
        assert len(samples)==4 and units[metrics[4]]=="ns"
        for i,r in enumerate(samples):
            width=2+i//2
            a=arm if i%2 else 0
            resource,=[x for x in resources if x["width"]==width and x["arm"]==a]
            assert r["Grid Size"]==f"(128, {width*8+1}, 1)" and r[metrics[0]]==resource["registers"]
            assert r["Kernel Name"].startswith(f'void panelDown<14, {resource["blocks"]},')
            rows.append(dict(profile=arm,width=width,arm=a,**{k:float(r[k].replace(",","")) for k in metrics}))
    save("benchmarks/v262-compute.csv",rows)
    save("benchmarks/v262-resource.csv",resources)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1]=="extract":
        save("benchmarks/v262-panels.csv",extract(262)+extract(263))
    elif sys.argv[1]=="profile":
        profile()
    else:
        assert sys.argv[1]=="report"
        report()
