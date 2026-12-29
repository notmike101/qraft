"""Check private opening IDs and exact same-chunk projection reuse."""
from collections import defaultdict
from math import isfinite
from statistics import median
from basalt70 import functions, instructions
from strip73 import identity
from tiles94 import save
from array import array
from pathlib import Path
import json
import sys
from opening58 import B, read, digest, signatures


def inputs(root=Path(".")):
    import subprocess
    fixed, = signatures(root/"results/v147-eight147","prompt_ids ")
    assert [fixed]==signatures(root/"results/v147-keep179","prompt_ids ")
    fixed = list(map(int,fixed.split()[1:]))
    frozen = root/"results/agent57-cache-packed-inputs"
    hashes = {p.name:digest(p.read_bytes()) for p in frozen.glob("*.txt")}
    assert hashes==json.loads((root/"results/agent147-cache-eight147/agent.json").read_bytes())["prompt_sha256"]
    text = subprocess.check_output([root/"build/shared65/history65.exe",frozen])
    turns = [list(map(int,line.split())) for line in text.splitlines()]
    assert len(fixed)==150000 and list(map(len,turns))==[192574,606,747,752]
    ids = array("i",fixed+turns[0])
    assert sys.byteorder=="little" and ids.itemsize==4 and min(ids)>=0 and max(ids)<248320
    return ids.tobytes()

EXE=Path("build/mixer191b/first_rows.exe")
BINARY="29cf9792435e5a033fe149c08894fa049ca791b1955f03d0d199131b1464f689"
PRIVATE=Path("results/v191-inputs.bin")
INPUTS="97d9f0eb97fd4ac7a57157832ccb27d38efa4b8805922d0ac7f041d43b5eeb08"
ORDER=((0,1,2),(2,1,0),(1,2,0),(0,2,1),(2,0,1),(1,0,2))
SEEDS=(191,192)
LENGTHS=(150000,192574)
CHALLENGE=(1,256,17,256,129)


def reference():
    names=("_Z12zipPositionsILi4ELi2048ELi2048E","_Z12zippedPromptILi2048ELi4ELi4ELi16ELi4ELi3ELb0ELi128ELb0E",
           "_ZN11packed_norm9normalizeILb0","_ZN11packed_norm13downActivated","_ZN11packed_norm10upCombined",
           "_Z6expandPK5Input")
    result={r["symbol"]:r for r in read(B/"v147-instructions.csv") if r["symbol"].startswith(names)}
    assert len(result)==6
    return result


def machine():
    assert digest(EXE.read_bytes())==BINARY
    names=list(reference())+[s for s in functions(EXE) if "first_rows" in s]
    for name,(count,sha) in sorted(instructions(EXE,names).items()):
        yield dict(symbol=name,count=count,sha256=sha)


def audit():
    old=reference()
    refs=read(B/"v191-instructions.csv")
    assert len(refs)==len({r["symbol"] for r in refs})==14
    for r in refs:
        if r["symbol"] in old:
            assert old.pop(r["symbol"])==r
        else:
            assert "first_rows" in r["symbol"] and int(r["count"])>0 and len(r["sha256"])==64
    assert not old


def samples():
    source=PRIVATE.read_bytes()
    assert digest(source)==INPUTS and len(source)==sum(LENGTHS)*4
    tokens=array("i")
    tokens.frombytes(source)
    for seed in SEEDS:
        path=Path(f"results/v191b-rows-{seed}")
        identity(path,BINARY)
        assert not path.with_suffix(".err").read_bytes().strip()
        for r in read(path.with_suffix(".csv")):
            task=int(r["task"])
            if task>=0:
                i=sum(LENGTHS[:task])+256*int(r["chunk"])
                assert len(set(tokens[i:i+256]))==int(r["unique"])
            yield r


def summaries(rows):
    it=iter(rows)
    previous={}
    for seed in SEEDS:
        setup={}
        for task,length in enumerate((0,*LENGTHS),-1):
            chunks=range(len(CHALLENGE)) if task<0 else range(length//256)[::1 if seed%2 else -1]
            times=defaultdict(list)
            for chunk in chunks:
                order=ORDER[(seed+chunk)%6]
                group={}
                for pos,arm in enumerate(order):
                    r=next(it)
                    assert [int(r[k]) for k in ("seed","task","chunk","position","arm","exact")]==[
                        seed,task,chunk,pos,arm,256*12288]
                    assert int(r["free_bytes"])>=640*1024**2
                    assert all(isfinite(float(r[k])) and float(r[k])>0 for k in ("setup_us","projection_us"))
                    assert setup.setdefault(arm,r["setup_us"])==r["setup_us"]
                    kept,unique=int(r["kept"]),int(r["unique"])
                    assert 1<=kept<=256 and 1<=unique<=256
                    if arm==0:
                        assert kept==256
                    else:
                        if task<0:
                            assert kept==unique==CHALLENGE[chunk]
                        assert previous.setdefault((task,chunk),(kept,unique))==(kept,unique)
                    group[arm]=float(r["projection_us"])
                if task<0:
                    continue
                for arm in (1,2):
                    first=int(order.index(arm)<order.index(0))
                    for side in (-1,first):
                        times[arm,side].append((group[0],group[arm],*previous[task,chunk]))
            for (arm,first),values in sorted(times.items()):
                control,test,u,ids=zip(*values)
                assert (len(values)==len(chunks) if first==-1 else abs(2*len(values)-len(chunks))<=3)
                yield dict(seed=seed,task=task,arm=arm,candidate_first=first,chunks=len(values),
                           positions=256*len(values),unique=sum(ids),kept=sum(u),padded=sum((x+15)//16*16 for x in u),
                           wins=sum(b<a for a,b in zip(control,test)),control_ms=round(sum(control)/1000,6),
                           test_ms=round(sum(test)/1000,6),saved_ms=round((sum(control)-sum(test))/1000,6),
                           change_pct=round(100*(sum(test)/sum(control)-1),5),
                           median_pct=round(median(100*(b/a-1) for a,b in zip(control,test)),5))
    assert next(it,None) is None


def timeline():
    import sqlite3
    from contextlib import closing
    base=Path("profiles/v191b-timeline")
    identity(base,BINARY)
    with closing(sqlite3.connect(base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)) as db:
        it=db.execute("""SELECT s.value,k.start,k.end,k.graphId,k.graphNodeId
                         FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
                         WHERE k.graphId IS NOT NULL ORDER BY k.start""")
        ids={}
        for task,chunk,arm,node,expected in stages():
            op,start,end,graph,key=next(it)
            assert op==expected and ids.setdefault((arm,node),(graph,key))==(graph,key)
            yield dict(task=task,chunk=chunk,arm=arm,node=node,kernel=op,ns=end-start,
                       gap_ns=0 if node==0 else start-prev)
            prev=end
        assert next(it,None) is None and len(set(ids.values()))==12


def stages():
    for task,chunk in [(-1,i) for i in range(5)]+[(0,292),(1,376)]:
        for arm in ORDER[(191+chunk)%6]:
            names=("match","index","pack","project","scatter") if arm else ("zipPositions","zippedPrompt")
            for node,op in enumerate(names):
                yield task,chunk,arm,node,op


def audit_trace():
    for spec,r in zip(stages(),read(B/"v191-systems.csv"),strict=True):
        assert (*[int(r[k]) for k in ("task","chunk","arm","node")],r["kernel"])==spec
        assert int(r["ns"])>0
        if not int(r["node"]):
            assert int(r["gap_ns"])==0
        else:
            assert int(r["gap_ns"])>-min(prev,int(r["ns"]))
        prev=int(r["ns"])


def check():
    audit()
    audit_trace()
    rows=read(B/"v191-rows.csv")
    result=list(summaries(rows))
    assert len(result)==24 and [{k:str(v) for k,v in r.items()} for r in result]==read(B/"v191-summary.csv")
    for r in result:
        if r["candidate_first"]==-1:
            print(r)
    print("Minimum free MiB",min(int(r["free_bytes"]) for r in rows)/1024**2)


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["prepare"],["export"]):
        raise SystemExit("Use assertions. Private inputs and binaries are required to prepare or export.")
    if sys.argv[1:]==["prepare"]:
        data=inputs()
        assert digest(data)==INPUTS
        with PRIVATE.open("xb") as dst:
            dst.write(data)
    else:
        if sys.argv[1:]:
            assert "ERROR SUMMARY: 0 errors" in Path("results/v191b-memcheck.log").read_text()
            data=list(samples())
            stats=list(summaries(data))
            save(191,"systems",list(timeline()))
            save(191,"instructions",list(machine()))
            save(191,"rows",data)
            save(191,"summary",stats)
        check()
