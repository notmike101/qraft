"""Diagnostic only. Hold the existing agent handshake before supplying tool results."""
from datetime import datetime
from pathlib import Path
import csv
import json
import os
import shutil
import sys
import time

from opening58 import B, digest, process, read
from session68 import BINARY, NATIVE, save
from trials68 import PAIRS
from trials62 import validate

CONTROL = ("agent68-cache-overlap68", "agent68-cache-overlap68b")
PAUSES = {"agent68-cache-pause68":(2,10,30), "agent68-cache-pause68b":(30,10,2)}


def run(name):
    from agent15 import Session, dump, reuse
    from agent_report import summary
    import bench

    class Paused(Session):
        pending = None

        def poll(self, proc, folder):
            i = len(self.checks)
            if i>=self.count-1:
                return
            if self.pending is None:
                if f"agent_done={i} " not in (folder/"log.txt").read_text(errors="replace"):
                    return
                self.pending = time.perf_counter()
                self.detected = datetime.now().isoformat()
            if time.perf_counter()-self.pending < PAUSES[name][i]:
                return
            before = datetime.now().isoformat()
            waited = time.perf_counter()-self.pending
            super().poll(proc,folder)
            assert len(self.checks)==i+1
            events.append(dict(turn=i+1,requested=PAUSES[name][i],observed=waited,
                               detected=self.detected,before=before,sent=datetime.now().isoformat()))
            self.pending = None
            dump(folder/"pauses.json",events)

    assert os.environ.get("QRAFT_CLOCK_LOG")=="1"
    _,meta = process(CONTROL[0])
    assert digest(NATIVE.read_bytes())==BINARY==meta["sha256"]
    exe=Path("build")/f"v4-{name}.exe"
    root=Path("results",name+"-inputs")
    folder=Path("results",name)
    if exe.exists() or root.exists() or folder.exists():
        raise FileExistsError(name)
    args=meta["args"][1:]
    args[args.index("--agent-session")+1]=str(root)
    reuse(root,"agent57-cache-packed","cache")
    shutil.copy2(NATIVE,exe)
    os.environ["QWEN_EXE"]=str(exe)
    events=[]
    session=Paused(root,"cache")
    bench.run(name,args,on_poll=session.poll)
    session.finish(folder)
    summary(name)
    assert len(events)==3


def export():
    timings,windows=[],[]
    for label in (*CONTROL,*PAUSES):
        root,meta=process(label)
        requests=validate(label,True,True,PAIRS)
        with (root/"clocklog.csv").open(newline="") as src:
            raw=list(csv.reader(src,skipinitialspace=True))[1:]
        stamps=[datetime.strptime(r[0],"%Y/%m/%d %H:%M:%S.%f") for r in raw]
        holds=json.loads((root/"pauses.json").read_bytes()) if label in PAUSES else [{}]*3
        for i,(item,hold) in enumerate(zip(requests[1:],holds,strict=True),1):
            if hold:
                assert hold["turn"]==i and hold["requested"]==PAUSES[label][i-1]
                begin,sent=[datetime.fromisoformat(hold[k]) for k in ("detected","sent")]
                offsets=[round((t-sent).total_seconds(),6) for t in stamps]
                chosen=[(dt,r) for r,dt,t in zip(raw,offsets,stamps) if t>=begin and dt<1.3]
                assert len([p for p in chosen if p[0]<0])>=2
                for dt,r in chosen:
                    windows.append(dict(label=label,turn=i,seconds_from_signal=dt,pstate=r[9],
                                        sm_mhz=int(r[5]),mem_mhz=int(r[6]),gpu_pct=int(r[2]),
                                        temp_c=float(r[3]),watts=float(r[4]),idle=int(r[10]=="Active"),
                                        sw_thermal=int(r[12]=="Active"),hw_thermal=int(r[13]=="Active")))
            timings.append(dict(label=label,turn=i,requested_s=hold.get("requested",0),
                                observed_s=round(hold.get("observed",0),6),
                                wall_s=round(meta["wall"],6),**{k:item[k] for k in
                                ("ttft_ms","last_ms","visible","eos","visible_tps","free","accepted",
                                 "rounds","expert_bytes","kv_bytes","output_ids_sha256","binary_sha256")}))
    save("resumes",timings)
    save("pauses",windows)


def check():
    from statistics import mean
    trials=read(B/"v68-trials.csv")
    timings=read(B/"v68-resumes.csv")
    samples=read(B/"v68-pauses.csv")
    assert len(timings)==12
    for label in (*CONTROL,*PAUSES):
        group=[r for r in timings if r["label"]==label]
        assert [int(r["turn"]) for r in group]==[1,2,3]
        for i,r in enumerate(group,1):
            ref=[a for a in trials if a["label"]==CONTROL[0]][i]
            assert all(r[k]==ref[k] for k in ("visible","eos","accepted","rounds","expert_bytes","kv_bytes",
                                               "output_ids_sha256","binary_sha256"))
            assert int(r["free"])>=640*2**20 and float(r["last_ms"])>float(r["ttft_ms"])>0
            assert int(r["requested_s"])==PAUSES.get(label,(0,0,0))[i-1]
            assert int(r["requested_s"])<=float(r["observed_s"])<int(r["requested_s"])+1
            points=[a for a in samples if a["label"]==label and int(a["turn"])==i]
            if label in PAUSES:
                before=[a for a in points if float(a["seconds_from_signal"])<0]
                after=[a for a in points if float(a["seconds_from_signal"])>=0]
                assert len(before)>=2 and after
                print(label,i,"held",r["observed_s"],"last state and clock",before[-1]["pstate"],
                      before[-1]["sm_mhz"],"first after",after[0]["sm_mhz"],
                      "TTFT ms",r["ttft_ms"],"idle",sum(int(a["idle"]) for a in before),len(before))
            else:
                assert not points
                assert float(r["ttft_ms"])==float([a for a in trials if a["label"]==label][i]["ttft_ms"])
    for i in (1,2,3):
        a,b=[mean(float(r["ttft_ms"]) for r in timings if int(r["turn"])==i and (r["label"] in PAUSES)==paused)
             for paused in (False,True)]
        print(i,"normal vs held mean TTFT, difference ms",round(a,3),round(b,3),round(b-a,3))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        export()
    elif len(sys.argv)==2 and sys.argv[1] in PAUSES:
        run(sys.argv[1])
        sys.exit()
    else:
        assert len(sys.argv)==1
    check()
