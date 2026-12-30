"""Build and audit fresh qualification runs. Raw prompts, replies and paths stay local."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
import sys

from agent_report import summary
from clocks68 import samples
from compare18 import histogram
from opening58 import B, digest, process, read, request_rows, signatures
from request_pairs import stream, follow
from thermal71 import windows
from tiles94 import save
from trials220 import PAIRS as STAGED

# Keep all three qualifications replayable. Consume the optional study selector first.
if sys.argv[1:2] in (["--tail"],["--join"]):
    from types import SimpleNamespace
    args = (*STAGED.arguments,"--sweep-tail")
    if sys.argv.pop(1)=="--join":
        from isa223 import NATIVE,BINARY
        VERSION = 223
        args += ("--join-draft",)
    else:
        from isa222 import NATIVE,BINARY
        VERSION = 222
    PAIRS = SimpleNamespace(version=VERSION,reference=STAGED.reference,binary=BINARY,arguments=args)
else:
    from isa220 import NATIVE
    PAIRS = STAGED
    VERSION = 221
V57 = "99b717d6c6522286a5188feffdcf55c8eac193c1528d3269dca192c402a977a9"
OLD = Path("../../build/pack57/spec150.exe")
ROOT = Path("results")
BASE = {True:"agent57-cache-packed",False:"v4-v57-live-packed-a"}
CONTROL = {True:"agent147-cache-eight147",False:"v147-eight147"}
HISTORY = {"cache":BASE[True],**{k:"agent30-"+k+"-live" for k in ("ledger","rollout","hot")},
           **{k:f"hold221-{k}-full" for k in ("batch","mail")}}
FIRST = {"fixed":150000,"cache":192574,"ledger":251669,"rollout":248830,"hot":251633}
# Start with the two modern arms adjacent, then invert all three. Alternate across workloads.
ORDER = {"fixed":(57,147,PAIRS.version),"cache":(PAIRS.version,147,57),
         "batch":(57,PAIRS.version),"mail":(PAIRS.version,57),
         "ledger":(57,PAIRS.version),"rollout":(PAIRS.version,57),"hot":(57,PAIRS.version)}
if VERSION>=222:
    FIRST.update(batch=194007,mail=195398)
    before = 220 if VERSION==222 else 222
    ORDER["fixed"] = (57,147,before,VERSION)
    ORDER["cache"] = ORDER["fixed"][::-1]
RUNS = [(f"q{VERSION}-{case}-{arm}-{side}",case,arm)
        for case,arms in ORDER.items()
        for side,order in (("a",arms),("b",arms[::-1])) for arm in order]
# The first batch fixture had only 121,247 tokens. Retain the failed start and
# use a different label for every expanded independent case.
RUNS = [(name+"-full" if case in ("batch","mail") else name,case,arm) for name,case,arm in RUNS]


SINGLE = ("ledger","rollout","hot")
if VERSION==223:
    # Within the remaining time, use both orders on the primary and
    # independent cases. Reserve one fresh pair for each capacity check.
    RUNS = [(n,c,a) for n,c,a in RUNS if c not in SINGLE or n.endswith("-a")]


if VERSION==221:
    # The first rollout stopped after turn 0 when a tool data file was missing.
    RUNS = [(n+"-retry" if n=="q221-rollout-220-a" else n,c,a) for n,c,a in RUNS]


def snapshot(path,*,initial=False):
    # Only the first turn, source files and read history are staged.
    paths = sorted(p for p in path.iterdir() if p.is_file())
    if initial:
        paths = [p for p in paths if not p.name.startswith("turn-") or p.name=="turn-0.txt"]
    assert {"case.txt","manifest.json","turn-0.txt"} <= {p.name for p in paths}
    return digest(b"".join(p.name.encode()+b"\0"+hashlib.sha256(p.read_bytes()).digest() for p in paths))


INITIAL = {
    "cache":"5c3d0029adb260f15b0f0698aeb5d70224f2cc0e8675db6e96934590a2b77993",
    "ledger":"92519ef4a5df4fbc4b8614fd46c0f1783c2a98e0a3df3fdad7e0f90e38a0bc3f",
    "rollout":"1a36cfb57bd8dedd8470e31f0a6146b816d8230237a76d434cd2527843f3f961",
    "hot":"e86e2c91a81a3efa5c41150475ecb3b2672ab749554aa5a2191fc0e5c0fd8e18",
    "batch":"af452e6d8344a242684863776ca2143c2bbbd60c68016d8b6e21b9ea20616894",
    "mail":"5b88725e45a635d632168fb858e7b2ee03a1ea61fdec4cfe9c0c5a58227bd8e8",
}
TOOL_FILES = {
    "rollout":{
        "v4-v29-live-tiles-a/timings.csv":"0b4b5452e9563ef3210a99c4254a7cd2f0b7eb0638beb53985714cfc4c5e6fc0",
        "v4-v29-live-tiles-b/timings.csv":"a9c5614718228c29705fe47da5f31fbf6033bd1287807ed3d813225d5373d4d7",
    },
    "hot":{
        "v22-protection.txt":"ee3706a5c7e513fc3d930cb564552d8a2b2ac756d4ab311cd521091a9270801b",
        "v29-cost.txt":"7b4e573c698c655dfd566ffe5fae0161c2256b93313afa51eadc51c91fedf7b1",
        "v29-live-tiles-gate.txt":"86f33a88252de67e304f37e2c9a6321f3562a25c37db9ce80b4ec8176afb37d4",
    },
}


def preflight(case):
    assert snapshot(ROOT/(HISTORY[case]+"-inputs"),initial=True)==INITIAL[case],case
    for file,sha in TOOL_FILES.get(case,{}).items():
        assert digest((ROOT/file).read_bytes())==sha,file


def original(case,arm):
    agent = case!="fixed"
    source = (BASE if arm==57 else CONTROL)[agent]
    meta = json.loads((ROOT/source/"identity.json").read_bytes())
    assert meta["sha256"]==(V57 if arm==57 else PAIRS.reference)
    args = meta["args"][1:]
    assert args[args.index("--vocab")+1]=="26624"
    assert args[args.index("--expert-keep")+1]==("96" if arm==57 else "0")
    assert args[args.index("--host-workers")+1]=="8"
    assert arm in ORDER[case]
    if arm>=220:
        at = args.index("--eight-chunks")+1
        args[at:at] = PAIRS.arguments if arm==PAIRS.version else (
            STAGED.arguments if arm==220 else (*STAGED.arguments,"--sweep-tail"))
    return args


def settings(label,case,arm):
    args = original(case,arm)
    if case!="fixed":
        args[args.index("--agent-session")+1] = str(ROOT/(label+"-inputs"))
        six = case in ("ledger","rollout")
        args[args.index("--runs")+1] = "6" if six else "4"
        args[args.index("--max-new")+1] = "768" if six else "1536"
    return args


def plan(label,case,arm):
    assert (label,case,arm) in RUNS
    exe = OLD if arm==57 else NATIVE
    assert digest(exe.read_bytes())==(V57 if arm==57 else PAIRS.binary)
    assert not (ROOT/label).exists() and not (ROOT/(label+"-inputs")).exists()
    assert not Path(f"build/v4-{label}.exe").exists()
    args = settings(label,case,arm)
    if case=="fixed":
        assert args[2]=="--fresh"
        assert json.loads((ROOT/"code150-fast"/"identity.json").read_bytes())["args"][-1]==args[3]
        cmd = ["tools/spec150.py",label,*args[:3],*args[4:]]
    else:
        preflight(case)
        cmd = ["tools/agent15.py",case,label,"--history",HISTORY[case],"--candidate",str(exe),
               "--draft-rows","26624","--source-ranks","benchmarks/python314.ids",
               "--protected-experts",args[args.index("--expert-keep")+1],*args[args.index("--group-draft"):]]
    return dict(label=label,case=case,arm=arm,version=VERSION,exe=str(exe),cmd=cmd)


def audit(label,case,arm):
    root,meta = process(label)
    assert meta["args"][1:]==settings(label,case,arm)
    assert meta["sha256"]==(V57 if arm==57 else PAIRS.binary)
    manifest = json.loads((ROOT/f"v{VERSION}-files.json").read_text(encoding="utf-8-sig"))
    loaded = json.loads((ROOT/f"v{VERSION}-loaded-{label}.json").read_text(encoding="utf-8-sig"))
    assert len(loaded)==5 and loaded==[r["Path"] for r in manifest[-5:]]
    assert [(Path(r["Path"]).name,r["Hash"].lower()) for r in manifest]==[
        (r["file"],r["sha256"]) for r in read(B/"v58-artifacts.csv")]
    tails = signatures(root,"sweep_tail ")
    assert signatures(root,"join_draft=")==(["join_draft=1"] if arm==223 else [])
    if arm<222:
        assert not tails
    elif case in ("fixed","cache"):
        assert tails==(["sweep_tail pos=149760 rows=240 first=240 second=0"] if case=="fixed" else
                       ["sweep_tail pos=192256 rows=318 first=128 second=190"])
    if arm!=57:
        assert signatures(root,"min_free_vram_mib=")==["min_free_vram_mib=640 min_free_ram_mib=16384"]
    agent = case!="fixed"
    rows = request_rows(label,root,meta,agent,arm!=57)
    assert len(rows)==(6 if case in ("fixed","ledger","rollout") else 4)
    histogram(root,rows)
    assert int(rows[0]["cached"])==0 and all(int(t["cached"])>0 for t in rows[1:])
    if case in FIRST:
        assert int(rows[0]["evaluated"])==FIRST[case]
    reference = next(n for n,c,_ in RUNS if c==case)
    ref = ROOT/reference
    if agent:
        src = ROOT/(label+"-inputs")
        preflight(case)
        assert snapshot(src,initial=True)==INITIAL[case]
        assert snapshot(src)==snapshot(ROOT/(reference+"-inputs"))
        report = summary(label,persist=False)
        tasks = read(root/"turns.csv")
        assert len(tasks)==len(rows)==len(report["turns"])
        # csv.DictWriter represents None (no 32nd token on short turns) as an empty cell.
        for t,actual in zip(tasks,report["turns"],strict=True):
            assert all(t[k]==("" if v is None else str(v)) for k,v in actual.items())
        assert all(int(t["occupied"])<=262144 for t in tasks)
    else:
        assert [int(t["cached"]) for t in rows]==[0]+[150000]*5
        assert all(t["eos"]=="1" for t in rows)
        tasks = [dict(task="fixed",passed="",occupied="") for _ in rows]
    outputs = (root/"out.txt").read_bytes()
    for frozen in ([ref,ROOT/BASE[agent]] if case in ("fixed","cache") else [ref]):
        assert (frozen/"out.txt").read_bytes()==outputs
        for key in ("prompt_ids ","generated_ids ","cached="):
            assert signatures(root,key)==signatures(frozen,key),key
        assert [r.split("eos=")[1].split()[0] for r in signatures(root,"run=")]==[
               r.split("eos=")[1].split()[0] for r in signatures(frozen,"run=")]
        if agent:
            baseline = read(frozen/"turns.csv")
            for a,b in zip(tasks,baseline,strict=True):
                assert all(a[k]==b[k] for k in ("input","added","cached","occupied","visible","eos","task","passed"))
    for i,(t,task) in enumerate(zip(rows,tasks,strict=True)):
        t.pop("shape_q8")
        t.update(case=case,arm=arm,turn=i,task=task["task"],passed=task["passed"],occupied=task["occupied"],
                 output_bytes_sha256=digest(outputs),input_files_sha256=snapshot(src) if agent else "",
                 args_sha256=digest(json.dumps(meta["args"][1:]).encode()))
    return rows


def resources(label,case,arm):
    root,meta = process(label)
    host = read(root/"host.csv")
    mem = read(root/"wddm.csv")
    gpu = read(root/"gpu.csv")
    free = min(int(s["system_available"]) for s in host)
    assert free>=16384*2**20
    links = sorted({(int(s[-2]),int(s[-1])) for row in gpu
                    if int((s:=list(row.values()))[2])>=80})
    def integral(k):
        pairs = [(float(s["seconds"]),int(s[k])) for s in host if s[k] and int(s[k])>=0]
        assert len(pairs)>2
        return round(sum((v+w)*0.5*(u-t) for (t,v),(u,w) in zip(pairs,pairs[1:])))
    return dict(label=label,case=case,arm=arm,free_ram=free,
                max_dedicated=max(int(s["dedicated"]) for s in mem),
                max_shared=max(int(s["shared"]) for s in mem),
                max_working_set=max(int(s["working_set"]) for s in host),
                peak_device_mib=max(int(list(s.values())[1]) for s in gpu),
                high_load_links=" ".join(f"Gen{a}x{b}" for a,b in links),
                sampled_rx_kib=integral("gpu_rx_KiBs"),sampled_tx_kib=integral("gpu_tx_KiBs"))


def export(runs):
    ensure = [audit(*run) for run in runs]
    starts = [process(n)[1] for n,_,_ in runs]
    t0 = datetime.fromisoformat(starts[0]["started"])
    attempts = []
    for (label,case,arm),meta in zip(runs,starts,strict=True):
        start = (datetime.fromisoformat(meta["started"])-t0).total_seconds()
        if attempts:
            assert start>=attempts[-1]["start_s"]+attempts[-1]["wall_s"]
        attempts.append(dict(label=label,case=case,arm=arm,start_s=start,
                             wall_s=meta["wall"],pid=meta["pid"],exit_code=meta["code"]))
    save(VERSION,"attempts",attempts)
    save(VERSION,"trials",[t for turns in ensure for t in turns])
    save(VERSION,"resources",[resources(*run) for run in runs])
    layout = [(n,c!="fixed",arm) for n,c,arm in runs]
    clocks = list(samples(VERSION,layout))
    save(VERSION,"clocks",clocks)
    power = list(windows(clocks,layout,"arm"))
    for row,(_,case,_) in zip(power,runs,strict=True):
        row["case"]=case
    save(VERSION,"power",power)


def metrics(rows):
    fresh = [t for t in rows if int(t["turn"])==0]
    warm = [t for t in rows if int(t["turn"])]
    return dict(prefill=mean(float(t["prefill_ms"]) for t in fresh)/1000,
                cold=mean(float(t["ttft_ms"]) for t in fresh)/1000,
                warm=mean(float(t["ttft_ms"]) for t in warm)/1000,
                wall=mean(float(t["process_s"]) for t in fresh),
                pooled=stream(rows),slowest=min(stream([t]) for t in rows),follow=follow(warm),
                per_round=sum(int(t["visible"])-1 for t in rows)/sum(int(t["rounds"]) for t in rows))


def check(runs):
    data = read(B/f"v{VERSION}-trials.csv")
    attempts = read(B/f"v{VERSION}-attempts.csv")
    assert [a["label"] for a in attempts]==[n for n,_,_ in runs]
    assert all(int(a["exit_code"])==0 for a in attempts)
    assert list(dict.fromkeys(t["label"] for t in data))==[n for n,_,_ in runs]
    power = read(B/f"v{VERSION}-power.csv")
    assert [a["label"] for a in power]==[a["label"] for a in attempts]
    for case,arms in ORDER.items():
        all_rows = [t for t in data if t["case"]==case]
        if not all_rows:
            continue
        refs = {}
        summary_rows = {}
        pairs = {}
        for n,c,arm in runs:
            if c!=case:
                continue
            rows = [t for t in all_rows if t["label"]==n]
            assert len(rows)==(6 if case in ("fixed","ledger","rollout") else 4)
            for i,t in enumerate(rows):
                assert int(t["seed"])==16+i and int(t["turn"])==i
                assert int(t["arm"])==arm and int(t["free"])>=640*2**20
                assert t["binary_sha256"]==(V57 if arm==57 else PAIRS.binary)
                invariant = tuple(t[k] for k in ("visible","cached","evaluated","eos","occupied","task","passed",
                                                  "output_ids_sha256","output_bytes_sha256","input_files_sha256"))
                assert refs.setdefault(i,invariant)==invariant
            pairs.setdefault(arm,[]).append(metrics(rows))
        for arm in arms:
            rows = [t for t in all_rows if int(t["arm"])==arm]
            result = metrics(rows)
            summary_rows[arm] = result
            print(case,arm,{k:round(v,6) for k,v in result.items()},"SD",
                  {k:round(stdev(p[k] for p in pairs[arm]),4) if len(pairs[arm])>1 else None for k in ("prefill","wall","pooled","follow")})
        candidate = summary_rows[PAIRS.version]
        for arm in arms:
            if arm==PAIRS.version:
                continue
            for control,new in zip(pairs[arm],pairs[PAIRS.version],strict=True):
                print(case,"vs",arm,"s saved prefill / wall",round(control["prefill"]-new["prefill"],3),
                      round(control["wall"]-new["wall"],3),"tok/s delta",round(new["pooled"]-control["pooled"],3))
        if case in ("fixed","cache"):
            gates = ([candidate["prefill"]<=118,candidate["pooled"]>=316,candidate["slowest"]>=300]
                     if case=="fixed" else [candidate["prefill"]<=155,candidate["pooled"]>=190,candidate["follow"]>=148])
            gates += [candidate[k]>=.98*summary_rows[147][k] for k in
                      (("pooled",) if case=="fixed" else ("pooled","follow"))]
            print(case,"timing gates",gates)
        if case!="fixed":
            print(case,"task checks",[(t["task"],t["passed"]) for t in all_rows if t["label"]==all_rows[0]["label"]])


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    if len(sys.argv)==1:
        check(RUNS)
    elif sys.argv[1:]==["preflight"]:
        for case in HISTORY:
            preflight(case)
            print(case,"input and tool hashes OK")
    elif sys.argv[1:]==["order"]:
        for i,run in enumerate(RUNS,1):
            print(i,*run)
    elif sys.argv[1:]==["export"]:
        export(RUNS)
        check(RUNS)
    else:
        mode,index = sys.argv[1:]
        assert 1<=int(index)<=len(RUNS)
        run = RUNS[int(index)-1]
        if mode=="plan":
            print(json.dumps(plan(*run)))
        elif mode=="audit":
            print(run,metrics(audit(*run)))
        else:
            raise ValueError(mode)
