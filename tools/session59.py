"""Full four-turn diagnostic on already verified tool input files. Never use these times for qualification."""
from collections import Counter
from contextlib import closing
import csv
import json
from pathlib import Path
import re
import shutil
from statistics import median
import sqlite3
import subprocess
import sys

from forecast59 import save
from opening58 import B, WIDTHS, digest, process, read, signatures, sweeps
from reply55 import target_rounds
from trials59 import SHA, verify

NSYS = Path(r"C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.1.3\target-windows-x64\nsys.exe")
SOURCE = "agent59-cache-plan59"
BASE = Path("profiles/v59-session")
BINARY = Path("build/v4-v59-session.exe")
DRAWS = BASE.with_suffix(".csv")
AUDIT = Path("results/agent58-cache-audit59-draws.csv")


def options():
    _, meta = process(SOURCE)
    assert meta["sha256"]==SHA
    args = meta["args"][1:]
    assert args[args.index("--runs")+1]=="4"
    return [*args, "--audit-draws", str(DRAWS)]


def idle():
    def smi(field):
        return subprocess.check_output(["nvidia-smi",field,"--format=csv,noheader,nounits"],text=True).strip()
    if int(smi("--query-gpu=memory.free")) < 23000:
        raise RuntimeError("insufficient VRAM")
    apps=smi("--query-compute-apps=process_name")
    if re.search(r"(python|spec150|llama|vllm|ninfer|strata|qwen\.exe|routed_tiles|narrow_input|prompt_zip|v4-)",apps,re.I):
        raise RuntimeError("GPU workload detected")


def capture():
    idle()
    verify(SOURCE,True,True)
    record(SOURCE,SHA,BINARY,BASE,__file__,options())


def record(label,sha,binary,base,script,args,source_exe=None,*,flush_ms=None):
    assert NSYS.is_file() and not binary.exists() and not list(base.parent.glob(base.name+".*"))
    # The verifier receives only three "next" handshakes on stdin. Tool responses
    # are read at the appropriate turn from the unmodified matched transcript.
    source = source_exe if source_exe is not None else Path(process(label)[1]["args"][0])
    shutil.copy2(source,binary)
    assert digest(binary.read_bytes())==sha
    base.with_suffix(".args").write_text(json.dumps(args))
    # This Windows Nsight installation kept the stdin probe waiting.
    # A local parent supplies the handshakes to the same binary instead.
    flags = ["profile","--sample=none","--cpuctxsw=none","--cuda-graph-trace=node"]
    if flush_ms is not None:
        assert type(flush_ms) is int and flush_ms>0
        flags.append(f"--cuda-flush-interval={flush_ms}")
    command = [sys.executable, script, "child"]
    idle()
    with base.with_suffix(".out").open("xb") as out, base.with_suffix(".log").open("xb") as err:
        subprocess.run([NSYS,*flags,"-t","cuda,nvtx","-o",base,*command],
                       stdin=subprocess.DEVNULL,stdout=out,stderr=err,check=True)
    with base.with_suffix(".export").open("xb") as out:
        subprocess.run([NSYS,"export","--type","sqlite","-o",base.with_suffix(".sqlite"),
                        base.with_suffix(".nsys-rep")],stdout=out,stderr=subprocess.STDOUT,check=True)


def validate(db):
    return verify_trace(db,SOURCE,SHA,BINARY,BASE,__file__,options())


def verify_trace(db,label,sha,binary,base,script,args,*,schedule=None):
    assert digest(binary.read_bytes())==sha
    assert json.loads(base.with_suffix(".args").read_text())==args
    root, _ = process(label)
    launch = dict(db.execute("SELECT name,value FROM META_DATA_CAPTURE WHERE name LIKE 'PROCESS_0:%'"))
    assert Path(launch["PROCESS_0:COMMAND"]).name.lower()=="python.exe"
    assert Path(launch["PROCESS_0:ARGUMENT_0"]).resolve()==Path(script).resolve()
    assert launch["PROCESS_0:ARGUMENT_1"]=="child"
    contents = [r[0] for r in db.execute("""SELECT s.value FROM ProcessStreams p JOIN StringIds s
        ON s.id=p.contentId WHERE length(s.value)>0""")]
    log, = [s for s in contents if "agent_done=3" in s]
    output = (root/"out.txt").read_text(encoding="utf-8")
    assert output in contents
    for key in ("generated_ids ","cached=","widths_123468 ","agent_done=","expert_cache ","bank_steps=",
                "kv_misses=","future_sweep ","sweep_space=","four_windows=","six_windows=","eight_windows=","ten_windows="):
        expected = signatures(root,key)
        if schedule:
            expected = schedule.logs.get(key,expected)
        assert [s for s in log.splitlines() if s.startswith(key)]==expected,key
    stops = re.findall(r"run=(\d+) seed=(\d+) visible=(\d+) eos=(\d+)",log)
    assert stops==[("0","16","1536","0"),("1","17","612","1"),("2","18","1185","1"),("3","19","1182","1")]
    return log


def extract_targets(db,live,expected=2358):
    ranges = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='target verify' ORDER BY start"))
    assert len(ranges)==len(live)==expected
    calls = list(db.execute("""SELECT start,end FROM CUPTI_ACTIVITY_KIND_RUNTIME
        JOIN StringIds ON nameId=id WHERE value LIKE 'cudaGraphLaunch%' AND start>=? ORDER BY start""",
                            (ranges[0][0],)))
    # Graphs for tool feedback and draft replay also execute between live rounds.
    # Include only kernels in target verification ranges.
    rows = db.execute("""SELECT k.start,k.end,s.value,k.graphId,k.gridY FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.shortName=s.id WHERE k.start>=? ORDER BY k.start""",(ranges[0][0],))
    kernels, cursor = [],0
    for row in rows:
        while cursor<len(ranges) and ranges[cursor][1]<=row[0]:
            cursor+=1
        if cursor==len(ranges):
            break
        if ranges[cursor][0]<=row[0]:
            assert row[1]<=ranges[cursor][1]
            kernels.append(row)
    summary = []
    for step,(r,(turn,width)) in enumerate(zip(target_rounds(ranges,calls,kernels),live,strict=True)):
        assert r["step"]==step and r["width"]==width
        summary.append(dict(turn=turn,**r))
    return summary


def audit():
    assert Path("results/agent59-cache-plan59-inputs").is_dir()
    plans = {}
    # The host program computes choices from the audited probabilities only.
    text = subprocess.check_output(["build/wide59/draw_policy.exe",AUDIT],text=True)
    for row in csv.DictReader(text.splitlines()):
        if row["rate"]=="250" and row["weight"] in ("0","50"):
            plans[int(row["turn"]),int(row["pos"]),int(row["weight"])]=int(row["width"])
    updates,live = [],[]
    changes = []
    with AUDIT.open() as before, DRAWS.open() as after:
        for old,new in zip(csv.reader(before),csv.reader(after),strict=True):
            t,p=map(int,new[:2])
            assert old[:2]==new[:2] and len(old)==len(new)==15
            if not p:
                total = Counter(dict.fromkeys(("anchors","guard","different_width","different_match",
                                                "different_confidence","visible","different_feature","different_mass"),0))
            w = int(new[12])
            if w:
                active = total["anchors"]>=16 and p*2<total["anchors"]*5
                expected = plans[t,p,50 if active else 0] if p+8<=1536 else 1
                total["anchors"]+=1
                total["guard"]+=int(active)
                total["different_width"]+=int(w!=expected)
                total["different_match"]+=int(old[3]!=new[3])
                total["different_confidence"]+=int(old[5:12]!=new[5:12])
                changes.append(max(abs(float(x)-float(y)) for x,y in zip(old[5:12],new[5:12],strict=True)))
                assert w==int(new[4]) and min(int(new[3])+1,w)==int(new[13])
                live.append((t,w))
            total["visible"]+=1
            total["different_feature"]+=int(old[14]!=new[14])
            total["different_mass"]+=int(old[2]!=new[2])
            if p==0:
                updates.append(dict(turn=t))
            updates[-1].update(total)
    assert len(updates)==4 and sum(r["visible"] for r in updates)==4515
    assert sum(r["different_feature"]+r["different_mass"] for r in updates)==0
    assert len(changes)==2358
    print("max absolute change in seven confidences per live anchor, median/p95/max",
          median(changes),sorted(changes)[int(.95*len(changes))],max(changes))
    save("audit",updates)
    return live


def extract_tools(db,log):
    from reply55 import union
    spans=list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='known input' ORDER BY start"))
    sizes=[int(n) for n in re.findall(r"known_rows=(\d+) known_ms=",log)]
    assert len(spans)==3 and sizes==[600,744,744]
    rows=[]
    for turn,((start,end),count) in enumerate(zip(spans,sizes,strict=True),1):
        launches,=db.execute("""SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON r.nameId=s.id WHERE s.value LIKE 'cudaGraphLaunch%'
            AND start>=? AND end<=?""",(start,end)).fetchone()
        assert launches==count//8
        nodes=list(db.execute("""SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON k.shortName=s.id WHERE k.start>=? AND k.end<=? ORDER BY k.start""",(start,end)))
        byname=Counter(n for _,_,n in nodes)
        assert byname["copyPlanes"]==40*launches and byname["candidates"]==0
        busy=union(nodes)
        for name,n in byname.items():
            ns=sum(b-a for a,b,k in nodes if k==name)
            rows.append(dict(turn=turn,rows=count,launches=launches,span_ns=end-start,busy_ns=busy,
                             kernel=name,calls=n,summed_ns=ns))
    save("known",rows)


def export():
    with closing(sqlite3.connect(BASE.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)) as db:
        log=validate(db)
        summary, shapes=sweeps(db,log)
        save("sweeps",summary)
        save("shapes",shapes)
        extract_tools(db,log)
        save("targets",extract_targets(db,audit()))


def check():
    audit_rows = read(B/"v59-audit.csv")
    assert [int(r["anchors"]) for r in audit_rows]==[839,327,569,623]
    assert [int(r["visible"]) for r in audit_rows]==[1536,612,1185,1182]
    assert sum(int(r["different_width"]) for r in audit_rows)==6
    assert all(int(r["different_mass"])==int(r["different_feature"])==0 for r in audit_rows)
    summary = read(B/"v59-sweeps.csv")
    assert [int(r["chunks"]) for r in summary]==[269,248,171,63]
    shapes = read(B/"v59-shapes.csv")
    assert {r["start_token"] for r in shapes} == {r["start_token"] for r in summary}
    totals = Counter()
    for sweep in summary:
        part = [r for r in shapes if r["start_token"] == sweep["start_token"]]
        s = {k:int(v) for k,v in sweep.items()}
        assert s["calls"] == sum(int(r["calls"]) for r in part)
        assert s["summed_ns"] == sum(int(r["elapsed_ns"]) for r in part)
        assert s["h2d_ns"] == s["h2d_overlap_ns"] + s["h2d_outside_ns"]
        assert s["span_ns"] == s["busy_ns"] + s["h2d_outside_ns"] + s["other_copy_only_ns"] + s["neither_ns"]
        totals.update(s)
    print("sweeps s, busy s, H2D GB, H2D s, overlapping s, outside s",
          *(round(totals[k]/1e9,4) for k in ("span_ns","busy_ns","h2d_bytes","h2d_ns",
                                            "h2d_overlap_ns","h2d_outside_ns")))
    costs = Counter()
    for r in shapes:
        costs[r["kernel"]] += int(r["elapsed_ns"])
    assert costs["routedTile"]>0
    print("sweep costs s",[(k,round(v/1e9,3)) for k,v in costs.most_common(6)])
    traffic=read(B/"v59-known.csv")
    tools=Counter()
    waits = [r for r in read(B/"v59-waits.csv") if r["label"] == SOURCE]
    assert [int(r["turn"]) for r in waits] == [1,2,3]
    print("follow-up seconds through bulk, through first token",
          *(round(sum(float(r[k]) for r in waits)/1000,4) for k in ("known_ms","ttft_ms")))
    for turn,wait in enumerate(waits,1):
        count = int(wait["known_rows"])
        assert count == (600,744,744)[turn-1]
        chunk=[r for r in traffic if int(r["turn"])==turn]
        assert chunk and sum(int(r["calls"]) for r in chunk if r["kernel"]=="copyPlanes")==count*5
        assert all(int(r["rows"])==count and int(r["launches"])*8==count and
                   0<int(r["busy_ns"])<=int(r["span_ns"]) for r in chunk)
        for r in chunk:
            tools[r["kernel"]]+=int(r["summed_ns"])
    print("tool kernels s",[(k,round(v/1e9,3)) for k,v in tools.most_common(8)])
    rows=read(B/"v59-targets.csv")
    assert [int(r["step"]) for r in rows]==list(range(2358))
    assert all(0<int(r["busy_ns"])<=int(r["span_ns"])<=int(r["target_ns"]) for r in rows)
    assert all(0<=int(r["gate_overlap_ns"])<=int(r["copy_ns"]) for r in rows)
    hist=Counter((int(r["turn"]),int(r["width"])) for r in rows)
    ref=read(B/"v59-rounds.csv")
    assert hist=={(int(r["run"]),int(r["width"])):int(r["rounds"]) for r in ref if r["label"]==SOURCE}
    narrow = [r for r in ref if r["label"]==SOURCE and int(r["width"])<=2]
    print("unprofiled widths 1 and 2, rounds, verifier s, full rounds s",
          sum(int(r["rounds"]) for r in narrow),
          *(round(sum(float(r[k]) for r in narrow)/1000,4) for k in ("verify_ms","total_ms")))
    for w in WIDTHS:
        group=[r for r in rows if int(r["width"])==w]
        print("width, rounds, target, busy, input, gate, down, copies, fill ms",w,len(group),
              *(round(sum(int(r[k+"_ns"]) for r in group)/len(group)/1e6,4)
                for k in ("target","busy","input","gate","down","copy","fill")))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["child"]:
        assert digest(BINARY.read_bytes())==SHA
        subprocess.run([BINARY,*options()],input=b"next\n"*3,check=True)
    elif sys.argv[1:]==["capture"]:
        capture()
    elif sys.argv[1:]==["export"]:
        export()
        check()
    elif not sys.argv[1:]:
        check()
    else:
        raise SystemExit("pass capture or export for private local data")
