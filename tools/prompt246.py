"""Independent compact and expanded prompt replays. Keep the raw CUDA events."""
import csv
from hashlib import sha256
import os
from pathlib import Path
from shutil import which
from statistics import median
import subprocess
import sys
from session59 import idle
from storage226 import save

exe=Path("build/q5m246/q6_prompt.exe")
samples=[(38400,2),(116736,6),(181248,14)]


def launch(action):
    root=os.environ["QRAFT_DYNAMIC35_ROOT"]
    idle()
    cmd=[exe,root,action]
    prefix=Path("profiles/v246-six")
    if action=="profile":
        from counters78 import METRICS
        assert not prefix.with_suffix(".ncu-rep").exists()
        cmd=[which("ncu.bat"),"--profile-from-start","off","--clock-control","none","--kernel-name-base","demangled",
             "--metrics",",".join(METRICS.values()),"-o",prefix,*cmd]
    with open(f"results/v246-{action}.log","xb") as log, open(f"results/v246-{action}.err","xb") as err:
        subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=err,check=True)


def summarize():
    totals=[]
    rows=[]
    for reverse,direction in enumerate(("forward","reverse")):
        with open(f"results/v246-{direction}.log") as f:
            data=iter(csv.DictReader(f))
            for pos,layer in samples[::1-2*reverse]:
                groups=[[] for _ in range(11)]
                for i in range(10):
                    for s in range(11):
                        r=next(data)
                        arm=10 if s==10 else (i+(9-s if reverse else s))%10
                        assert list(map(int,list(r.values())[:7]))==[pos,layer,reverse,i,s,arm,6]
                        assert float(r["us"])>0
                        groups[arm].append(float(r["us"]))
                        rows.append(r)
                base=median(groups[0])
                for arm,samples_us in enumerate(groups):
                    typical=median(samples_us)
                    totals.append(dict(position=pos,layer=layer,reverse=reverse,arm=arm,
                        median_us=typical,min_us=min(samples_us),max_us=max(samples_us),
                        time_ratio=typical/base if arm!=10 else "",
                        ratio_with_eight= (typical+median(groups[10])/8)/base if 5<=arm<=9 else ""))
                print(direction,layer,[round(median(g),2) for g in groups])
            assert next(data,None) is None
    save("benchmarks/v246-events.csv",rows)
    save("benchmarks/v246-summary.csv",totals)
    inputs=[]
    for pos,layer in samples:
        f=Path(f"results/q8-samples/{pos}-{layer}-2048-12288.bin")
        inputs.append(dict(position=pos,layer=layer,file_sha256=sha256(f.read_bytes()).hexdigest(),
                           exe_sha256=sha256(exe.read_bytes()).hexdigest()))
    save("benchmarks/v246-inputs.csv",inputs)


def counters():
    from counters78 import METRICS
    sys.path.insert(0,str(Path(which("ncu.bat")).parent/"extras/python"))
    import ncu_report as nr
    ctx=nr.load_report("profiles/v246-six.ncu-rep")
    rg=ctx.range_by_idx(0)
    assert rg.num_actions()==11
    rows=[]
    for arm in range(11):
        a=rg.action_by_idx(arm)
        name=a.name(nr.IAction.NameBase_DEMANGLED)
        expected="project" if not arm else "stripe" if arm<5 else "expandedProduct" if arm<10 else "expandRows"
        assert "dense_six::"+expected in name and a.metric_by_name("launch__block_size").value()==(256 if arm==10 else 128)
        r={k:a.metric_by_name(v).value() for k,v in METRICS.items()}
        rows.append(dict(arm=arm,kernel=name,**r))
        print(arm,r["registers"],r["local_ld"],round(r["fma_pct"],1),round(r["dram_read"]/1e6))
    save("benchmarks/v246-counters.csv",rows)


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=2 or sys.argv[1] not in ("forward","reverse","profile","summary","counters"):
        raise SystemExit("prompt246.py forward|reverse|profile|summary|counters")
    if sys.argv[1]=="counters":
        counters()
    elif sys.argv[1]=="summary":
        summarize()
    else:
        launch(sys.argv[1])
