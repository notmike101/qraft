"""Capture selected v89 Q8 projections on the four-turn frozen review."""
from contextlib import closing
import csv
import json
import re
import sqlite3
from pathlib import Path
from statistics import median
import subprocess
import sys

from basalt70 import instructions
from counters78 import METRICS
from opening58 import B, digest, read, tokens
from session59 import idle
import session89

EXE = Path("build/issue90/capture_q8.exe")
SAMPLES = Path("results/q8-samples")
CAP = Path("profiles/v90-observe")


def options():
    args = session89.options()
    assert args==json.loads(session89.BASE.with_suffix(".args").read_bytes())
    return [arg.replace(str(session89.BASE),str(CAP)) for arg in args]


def capture():
    assert not list(CAP.parent.glob(CAP.name+".*"))
    assert digest(EXE.read_bytes())==CAP_SHA
    args = options()
    idle()
    SAMPLES.mkdir()
    CAP.with_suffix(".args").write_text(json.dumps(args))
    CAP.with_suffix(".sha").write_text(digest(EXE.read_bytes()))
    with CAP.with_suffix(".log").open("xb") as out:
        subprocess.run([EXE,*args],input=b"next\n"*3,stdout=out,stderr=subprocess.STDOUT,check=True)
    for ext in (".bin",".csv"):
        assert CAP.with_suffix(ext).read_bytes()==session89.BASE.with_suffix(ext).read_bytes()
    assert len(list(SAMPLES.glob("*.bin")))==9




PHASES = (("early",38400,2),("middle",116736,6),("late",181248,14))
PRODUCTS = (("gdn",2048,12288),("out",4096,2048),("qsa",2048,8192))
SAMPLES_ORDER = [(phase,name,pos,layer+int(name=="qsa"),n,m)
                 for phase,pos,layer in PHASES for name,n,m in PRODUCTS]


def save(name,rows):
    with (B/f"v90-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def ordered(chunks):
    # Host-staged layers sweep across chunks, then each remaining window
    # traverses all resident layers. Track both operands to resolve collisions
    # with other projections using exactly the same grid dimensions.
    def pair(layer,index):
        yield layer,index,"qsa" if layer%4==3 else "gdn"
        yield layer,index,"out"
    for l in range(14):
        for j in range(chunks):
            yield from pair(l,j)
    start = 0
    while start<chunks:
        step = 6 if chunks-start>=6 else 1
        for l in range(14,40):
            for j in range(start,start+step):
                yield from pair(l,j)
        start += step


def systems():
    uri = session89.BASE.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        sweeps = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='prefill layer sweep' ORDER BY start"))
        shapes = {(n,m//64):key for key,n,m in PRODUCTS}
        names = {}
        for idx,s in db.execute("SELECT id,value FROM StringIds WHERE value LIKE 'void zippedPrompt<%'"):
            match = re.match(r"void zippedPrompt<\(int\)(2048|4096), \(int\)4, \(int\)4, \(int\)16, \(int\)4, \(int\)3,",s)
            if match:
                names[idx] = int(match[1])
        assert sorted(names.values())==[2048,4096]
        out = {}
        for (a,b),span in zip(sweeps,read(B/"v89-sweeps.csv"),strict=True):
            assert b-a==int(span["span_ns"])
            start = int(span["start_token"])
            rows = db.execute("""SELECT start,end,demangledName,gridZ FROM CUPTI_ACTIVITY_KIND_KERNEL
                        WHERE start>=? AND end<=? AND gridX=4 AND gridY=16 AND demangledName IN (?,?)
                        ORDER BY start""",(a,b,*names))
            for (x,y,key,z),(layer,j,product) in zip(rows,ordered(int(span["chunks"])),strict=True):
                assert shapes[names[key],z]==product,(start,layer,j,z)
                out[start+j*256,layer,product] = x,y
        assert len(out)==60080
        for phase,name,pos,layer,n,m in SAMPLES_ORDER:
            x,y = out[pos,layer,name]
            nearby = sorted(b-a for (_,_,kind),(a,b) in out.items() if kind==name and abs(a-x)<=5000000000)
            yield dict(phase=phase,projection=name,token=pos,layer=layer,inputs=n,outputs=m,
                       offset_ns=x-sweeps[0][0],grid_ns=y-x,calls=len(nearby),median_ns=median(nearby),
                       p10_ns=nearby[len(nearby)//10],p90_ns=nearby[len(nearby)*9//10])

FIELDS = dict(METRICS,active="sm__cycles_active.sum",elapsed="sm__cycles_elapsed.sum",
              hz="sm__cycles_elapsed.avg.per_second",fma_pipe="smsp__inst_executed_pipe_fma.sum",
              not_selected_pct="smsp__warp_issue_stalled_not_selected_per_warp_active.pct",
              dispatch_pct="smsp__warp_issue_stalled_dispatch_stall_per_warp_active.pct",
              local_st="l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum")


CAP_SHA = "9aad168064121fee834816f4a8ba433763a60d099f0063f2a4d45e6fa0277081"
REPLAY = Path("build/issue90/replay_q8.exe")
SHA = "752a19449d7e6d515634864f03495de159fb75007a391e7411103999ca01b86b"
REPORT = Path("profiles/v90-q8")


def review_turns(log,lines):
    stops = [dict(item.split("=") for item in line.split()) for line in lines if line.startswith("run=")]
    reference = [r for r in read(B/"v89-trials.csv") if r["label"]=="agent89-cache-norm89"]
    assert len(stops)==len(reference)==4
    keys = ("seed","visible","eos","rounds","proposals","accepted","rollbacks","fallbacks","free")
    ids = [r for r in lines if r.startswith("generated_ids ")]
    assert len(ids)==len(stops)
    root = Path("results/agent89-cache-norm89")
    merged = log.read_bytes()
    rendered = (root/"out.txt").read_bytes()
    turns = []
    first = 0
    for i,(r,seq) in enumerate(zip(stops,ids,strict=True)):
        answer = (root/f"answer-{i}.txt").read_bytes().replace(b"\n",b"\r\n")
        assert answer and answer in rendered
        last = merged.index((seq+"\r\n").encode(),first)
        # The review writes its answer immediately after the occupancy record.
        # Check both delimiters so extra bytes cannot pass as a substring.
        prior = reference[i]
        prefix = f"cached={prior['cached']} evaluated={prior['evaluated']}\r\n".encode()
        suffix = f"tail_skips run={i} ".encode()
        assert prefix+answer+suffix in merged[first:last]
        first = last + len(seq)
        turns.append(dict(**{k:r[k] for k in keys},output_ids_sha256=tokens(seq),
                          answer_bytes=len(answer),answer_sha256=digest(answer)))
    return turns


def collect():
    assert CAP.with_suffix(".sha").read_text()==digest(EXE.read_bytes())==CAP_SHA
    assert json.loads(CAP.with_suffix(".args").read_bytes())==options()
    meta = json.loads(REPORT.with_suffix(".hash").read_bytes())
    assert digest(REPLAY.read_bytes())==meta["Hash"].lower()==SHA
    assert Path(meta["Path"]).resolve()==REPLAY.resolve()
    for ext in (".bin",".csv"):
        assert CAP.with_suffix(ext).read_bytes()==session89.BASE.with_suffix(ext).read_bytes()
    lines = CAP.with_suffix(".log").read_bytes().decode(errors="replace").splitlines()
    assert "pack_norm=1" in lines and "q6_blocks=1" not in lines
    assert [r for r in lines if r.startswith("sampled ")]==[
        f"sampled token={pos} layer={l} n={n} m={m}" for _,_,pos,l,n,m in SAMPLES_ORDER]
    turns = review_turns(CAP.with_suffix(".log"),lines)
    save("turns",turns)
    for suffix in (".log",".memcheck"):
        log = REPORT.with_suffix(suffix).read_bytes().decode(errors="replace")
        assert re.findall(r"(?m)^(\d+,\d+,\d+,\d+,\d+)\r?$",log)==[
            f"{pos},{l},{n},{m},{m*256}" for _,_,pos,l,n,m in SAMPLES_ORDER]
        if suffix==".memcheck":
            assert "ERROR SUMMARY: 0 errors" in log
    live = {r["symbol"]:r["sha256"] for r in read(B/"v89-instructions.csv")
            if re.search(r"zippedPromptILi(2048|4096)ELi4ELi4ELi16ELi4ELi3E",r["symbol"])}
    assert len(live)==2
    capture_hash = instructions(EXE,list(live))
    replay_hash = instructions(REPLAY,list(live))
    save("instructions",[dict(symbol=k,control=v,capture=capture_hash[k][1],replay=replay_hash[k][1])
                         for k,v in live.items()])
    save("checks",[dict(item=key,sha256=digest(p.read_bytes()),size=p.stat().st_size) for key,p in
                   (("capture",EXE),("replay",REPLAY),("routes",CAP.with_suffix(".bin")),
                    ("draws",CAP.with_suffix(".csv")))])
    units,*rows = read(Path(str(REPORT)+"-raw.csv"))
    assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in rows})==1
    for r,(phase,key,token,l,n,m) in zip(rows,SAMPLES_ORDER,strict=True):
        assert r["CC"]=="8.6" and r["Process Name"]==REPLAY.name
        assert f"zippedPrompt<{n}, 4, 4, 16, 4, 3, 0, 128, 0>" in r["Kernel Name"]
        assert r["Grid Size"]==str((4,16,m//64)) and r["Block Size"]=="(128, 1, 1)"
        sample = SAMPLES/f"{token}-{l}-{n}-{m}.bin"
        assert sample.stat().st_size==n*m//32*34+256*(n+m)*4
        yield dict(phase=phase,projection=key,token=token,layer=l,inputs=n,outputs=m,
                   sample_sha256=digest(sample.read_bytes()),exact=256*m,
                   sms=r["device__attribute_multiprocessor_count"],
                   **{k:r[v].replace(",","") for k,v in FIELDS.items()})


def budget():
    clocks = read(B/"v89-thermal.csv")
    mix = {r["projection"]:r for r in read(B/"v87-mix.csv")}
    for r,trace,case in zip(read(B/"v90-compute.csv"),read(B/"v90-systems.csv"),SAMPLES_ORDER,strict=True):
        fields = ("phase","projection","token","layer","inputs","outputs")
        assert all(r[k]==trace[k]==str(v) for k,v in zip(fields,case,strict=True))
        phase,name,_,_,n,m = case
        assert r["sms"]=="82" and int(r["exact"])==256*m and len(r["sample_sha256"])==64
        assert all(float(r[k])>=0 for k in FIELDS)
        assert r["inst"]==mix[name]["grid_instructions"]
        assert 0<int(r["active"])<=int(r["elapsed"])
        assert int(trace["calls"])>0 and 0<int(trace["p10_ns"])<=float(trace["median_ns"])<=int(trace["p90_ns"])
        rates = [float(c["sm_mhz"]) for c in clocks if c["phase"]==phase and c["label"] in
                 ("agent89-cache-norm89","agent89-cache-norm89b")]
        assert len(rates)==2
        # One issue slot per scheduler, four schedulers per SM. This is an
        # optimistic lower bound for the same dynamic instruction stream.
        peak = int(r["sms"])*4*median(rates)*1e6
        floor = int(r["inst"])/peak*1e9
        active_pct = int(r["inst"])*25/int(r["active"])
        assert abs(float(r["issue_pct"])-active_pct)<3
        yield dict(phase=phase,projection=name,clock_mhz=median(rates),issue_floor_ns=round(floor),
                   observed_ns=trace["median_ns"],replay_pct=round(int(r["inst"])*25/int(r["elapsed"]),3),
                   modeled_pct=round(100*floor/float(trace["median_ns"]),3))


def check():
    checks = read(B/"v90-checks.csv")
    assert [(r["item"],r["sha256"]) for r in checks[:2]]==[("capture",CAP_SHA),("replay",SHA)]
    assert checks[2:]==read(B/"v89-checks.csv")[1:]
    live = {r["symbol"]:r["sha256"] for r in read(B/"v89-instructions.csv")
            if re.search(r"zippedPromptILi(2048|4096)ELi4ELi4ELi16ELi4ELi3E",r["symbol"])}
    for r in read(B/"v90-instructions.csv"):
        assert r["capture"]==r["control"]==r["replay"]==live.pop(r["symbol"])
    assert not live
    ref = [r for r in read(B/"v89-trials.csv") if r["label"]=="agent89-cache-norm89"]
    for fresh,old in zip(read(B/"v90-turns.csv"),ref,strict=True):
        assert all(int(fresh[k])==int(old[k]) for k in
                   ("seed","visible","eos","rounds","proposals","accepted","rollbacks","fallbacks"))
        assert int(fresh["free"])>=640*2**20
        assert fresh["output_ids_sha256"]==old["output_ids_sha256"]
        assert int(fresh["answer_bytes"])>0 and len(fresh["answer_sha256"])==64
    data = list(budget())
    assert [{k:str(v) for k,v in row.items()} for row in data]==read(B/"v90-budget.csv")
    for r in data:
        print(*r.values())


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["capture"]:
        capture()
    else:
        if sys.argv[1:]==["export"]:
            save("compute",list(collect()))
            save("systems",list(systems()))
            save("budget",list(budget()))
        else:
            assert len(sys.argv)==1
        check()
