"""Offline Q8 and grouped expert probes with the original FP32 accumulation."""
from collections import defaultdict
import csv
import json
import re
import subprocess
from pathlib import Path
from statistics import median
import sys

from opening58 import B, digest, read
from window69 import summaries
from zip60 import COUNTERS, SHAPES

BINARY = "0996a587d9c394df8debd7cb24d165d981115cb568901b67acd8404572176295"
WEIGHTS = "blk.0.attn_qkv_gate.weight"
SEEDS = {"words":range(70,74), "joint":range(70,72)}
HASHES = {"words":"6313425a7973cc11bcbbe8400ad6d0109c029efe5fd94d5d73a2ad75a03cf5ce",
          "joint":"f1e4a3c272f5e18cba9518521a7f1bcccd15c82a877ca2a0f8bb0d7bfd5cde17"}


def save(name,rows):
    with (B/f"v70-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify_binary(kind,base):
    meta = json.loads(base.with_suffix(".hash").read_bytes())
    assert digest(Path(meta["Path"]).read_bytes())==meta["Hash"].lower()==HASHES[kind]


def timings(kind):
    for seed in SEEDS[kind]:
        base = Path(f"results/v70-{kind}-{seed}")
        verify_binary(kind,base)
        assert not base.with_suffix(".err").read_bytes().strip()
        yield from read(base.with_suffix(".csv"))


def word_stats(data):
    rows = iter(data)
    values = defaultdict(list)
    for seed in SEEDS["words"]:
        for batch in (256,240):
            for key,(name,n,m) in SHAPES.items():
                for p in range(10):
                    reverse = (p+seed)%2
                    for j in range(10):
                        arm = 9-j if reverse else j
                        r = next(rows)
                        assert r["key"]==key
                        assert [int(r[k]) for k in ("n","m","batch","seed","pass","arm","exact")]==[
                            n,m,batch,seed,p,arm,batch*m]
                        assert 0<float(r["us"])<1e6
                        values[batch,name,seed,reverse,arm].append(float(r["us"]))
    assert next(rows,None) is None
    for name,n,m in SHAPES.values():
        for batch in (256,240):
            for arm in range(1,10):
                paired = []
                for seed in SEEDS["words"]:
                    for order in (0,1):
                        a,b = [values[batch,name,seed,order,i] for i in (0,arm)]
                        assert len(a)==len(b)==5
                        paired.append((median(a),median(b)))
                pct = [(b/a-1)*100 for a,b in paired]
                yield dict(projection=name,batch=batch,arm=arm,pairs=len(paired),wins=sum(v<0 for v in pct),
                           control_us=round(median(a for a,b in paired),4),
                           test_us=round(median(b for a,b in paired),4),
                           median_change_pct=round(median(pct),3),min_change_pct=round(min(pct),3),
                           max_change_pct=round(max(pct),3))


def metrics():
    for tag,bits,arm in PROFILES:
        key = WEIGHTS if tag=="words" else str(bits)
        base = Path(f"profiles/v70-{tag}-{bits}-{arm}")
        verify_binary(tag,base)
        assert json.loads(base.with_suffix(".args").read_bytes())==["70",key,str(arm)]
        units,*rows = read(Path(str(base)+"-raw.csv"))
        assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in rows})==1
        it = iter(rows)
        if tag=="words":
            names = [["zipPositions","zippedPrompt"],["zipPositions","twoWords"]]
        else:
            common = ["distribute","scheduleTails"]+["stageGate"]*(1 if bits==4 else 2)
            tail = "matrixExpert" if bits==4 else "routedTile"
            small = ["routedTile"]*2 if arm>=5 else ["pairedProjection"]
            names = [common+["routedTile","routedTile",tail]*2,common+["pairedProjection"]+small+[tail]*2]
        for group,stage in enumerate(names):
            for i,name in enumerate(stage):
                r = next(it)
                assert name in r["Kernel Name"] and r["CC"]=="8.6"
                yield dict(probe=tag,bits=8 if tag=="words" else bits,arm=arm,group=group,index=i,kernel=name,
                           grid=r["Grid Size"],block=r["Block Size"],
                           **{k:r[v].replace(",","") for k,v in COUNTERS.items()})
        assert next(it,None) is None


def stats(tag,rows):
    return word_stats(rows) if tag=="words" else summaries(tag,rows,SEEDS[tag])



def functions(file):
    rows = subprocess.check_output(["cuobjdump","-symbols",file],text=True)
    return [r.split()[-1] for r in rows.splitlines() if "STT_FUNC" in r and "STO_ENTRY" in r]


def instructions(file,names):
    data = subprocess.check_output(["cuobjdump","-sass","-fun",",".join(names),file],text=True)
    out = {}
    for part in data.split("Function : ")[1:]:
        name = part.split()[0]
        # Two printed 64-bit halves per instruction. Ignore the textual
        # disassembly, location labels and the container's debug metadata.
        payload = b"".join(bytes.fromhex(s) for s in re.findall(r"/\* 0x([0-9a-fA-F]{16}) \*/",part))
        assert name not in out and len(payload)>0 and len(payload)%16==0
        out[name] = (len(payload)//16,digest(payload))
    assert set(names)==set(out)
    return out


def compare_instructions():
    from session69 import BINARY as base_hash
    base = Path("build/route69/spec150.exe")
    test = Path("build/basalt70/pair_words.exe")
    live = Path("build/loads70/spec150.exe")
    assert digest(base.read_bytes())==base_hash and digest(live.read_bytes())==BINARY
    assert digest(test.read_bytes())==HASHES["words"]
    pair, = [k for k in functions(test) if "twoWordsILi2048ELi2ELi3ELb0ELb0ELb0E" in k]
    common = [k for k in functions(base) if "routedTile" in k or "zippedPrompt" in k]
    ref = {**instructions(test,[pair]),**instructions(base,common)}
    candidate = instructions(live,[pair]+common)
    assert len(ref)==17 and ref==candidate
    for name,(count,sha) in ref.items():
        yield dict(symbol=name,control_inst=count,control_sha256=sha,
                   integrated_inst=candidate[name][0],integrated_sha256=candidate[name][1])

def export():
    save("instructions",list(compare_instructions()))
    for tag in SEEDS:
        rows = list(timings(tag))
        save(tag,rows)
        save(tag+"-summary",list(stats(tag,rows)))
    save("compute",list(metrics()))
    for name in ("words","joint4","joint5"):
        log = Path(f"results/v70-mem-{name}.log").read_text(encoding="utf-8-sig")
        assert "ERROR SUMMARY: 0 errors" in log


def check():
    kernels = read(B/"v70-instructions.csv")
    assert len(kernels)==len({r["symbol"] for r in kernels})==17
    for r in kernels:
        assert 0<int(r["control_inst"])==int(r["integrated_inst"])
        assert r["control_sha256"]==r["integrated_sha256"] and len(r["control_sha256"])==64
    for tag in SEEDS:
        expected = list(stats(tag,read(B/f"v70-{tag}.csv")))
        assert [{k:str(v) for k,v in r.items()} for r in expected]==read(B/f"v70-{tag}-summary.csv")
        for r in expected:
            if tag=="joint" or r["batch"]==256:
                print(r.get("projection",r.get("bits")),r["arm"],r["wins"],r["median_change_pct"])
    profile = read(B/"v70-compute.csv")
    assert {(r["probe"],int(r["bits"]),int(r["arm"])) for r in profile}=={
        (tag,8 if tag=="words" else bits,arm) for tag,bits,arm in PROFILES}
    for tag,bits,arm in PROFILES:
        for group in (0,1):
            data = [r for r in profile if (r["probe"],int(r["bits"]),int(r["arm"]),int(r["group"]))==
                    (tag,8 if tag=="words" else bits,arm,group)]
            n = 2 if tag=="words" else 9+int(bits==5)-group*(2-int(arm>=5))
            assert [int(r["index"]) for r in data]==list(range(n))
            assert all(int(r["elapsed_ns"])>0 and int(r["inst"])>0 for r in data)


PROFILES = [("words",4,4),("words",4,1),("joint",4,3),("joint",5,3),("joint",4,5),("joint",5,5)]

if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        export()
    else:
        assert len(sys.argv)==1
    check()
