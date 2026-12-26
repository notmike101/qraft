"""Audit partial output projection, exact visible work, and demand transfers."""
import json
from pathlib import Path
import re
import sqlite3
import sys
from tempfile import TemporaryDirectory

from compare16 import process, signatures
from compare18 import compare
from trace_groups import summarize

r = Path("results")
live = ["v4-v26-live-share-"+c for c in "ab"]
base = ["v4-v25-live-multi-"+c for c in "ab"]
saved = {"v26-"+k: n*1024 for k,n in (("ref",64),("64",64),("96",96),("48",48),("80",80),("32",32))}


def audit(labels, agent=False, sizes=None):
    compare(labels,agent,("--share-head",),draft_rows=sizes)
    normal = None
    for label in labels:
        f,meta=process(label)
        args=meta["args"][1:]
        size=int(args[args.index("--vocab")+1])
        assert "--multi-row" in args and "--vector-head" in args and "--pad-banks" in args
        assert "--skip-uncertain" not in args and "--audit-experts" not in args
        shared = "26-" in label and not label.startswith("v26-ref")
        assert args.count("--share-head")==int(shared)
        binding=signatures(f,"shared_proposal_rows=")
        assert binding==([f"shared_proposal_rows={size} avoided_bf16_bytes={4096*size}"] if shared else [])
        assert f"vocab={size} target_vocab=248320" in signatures(f,"diagnostic=")[0]
        if shared:
            args.remove("--share-head")
        args[args.index("--vocab")+1]="draft"
        if agent:
            args[args.index("--agent-session")+1]="history"
        if normal is None:
            normal=args
        assert args==normal,label
        pool,=signatures(f,"expert_cache ")
        capacity=int(re.search(r"capacity=(\d+)",pool)[1])
        assert "keep=96 " in pool
        counts=[dict(x.split("=") for x in line.split()) for line in signatures(f,"bank_steps=")]
        kv=[dict(x.split("=") for x in line.split()) for line in signatures(f,"kv_misses=")]
        assert len(counts)==len(kv)==(4 if agent else 6)
        print(label,"slots",capacity,"expert misses",sum(int(x["misses"]) for x in counts),
              "expert B",sum(int(x["link_bytes"]) for x in counts),"KV B",sum(int(x["kv_link_bytes"]) for x in kv))


def cursor(label):
    from cursor_case import feedback
    from agent_report import summary
    folder,meta=process(label)
    inputs=r/(label+"-inputs")
    src=r/"agent26-cursor-count-inputs"
    for f in src.iterdir():
        assert (inputs/f.name).read_bytes()==f.read_bytes(), f
    info=summary(label,persist=False)
    assert info["input_tokens"]==236141 and info["share_head"] and len(info["turns"])==6
    checks=json.loads((folder/"checks.json").read_text())
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        for i,check in enumerate(checks):
            text=(folder/f"answer-{i}.txt").read_text(encoding="utf-8")
            verdict,msg=feedback(i,text,root)
            assert json.loads(json.dumps(verdict))=={k:v for k,v in check.items() if k!="tool_ms"}
            if i<5:
                assert msg==(inputs/f"turn-{i+1}.txt").read_text(encoding="utf-8")
        assert (root/"cursor.json").read_bytes()==(inputs/"cursor.json").read_bytes()
    print("Six live answers and five tool results replayed",label,checks[-1])


def traces():
    for arm in ("ref","64"):
        tag=f"v26-{arm}32"
        summarize(tag)
        path=Path("profiles")/tag
        args=json.loads(path.with_suffix(".args").read_text(encoding="utf-8-sig"))
        assert args[args.index("--vocab")+1]=="32768"
        assert ("--share-head" in args)==(arm=="64")
        assert process("v26-"+arm)[1]["sha256"]==json.loads(path.with_suffix(".hash").read_text(encoding="utf-8-sig"))["Hash"].lower()
        db=sqlite3.connect(path.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)
        rows=list(db.execute("""SELECT s.value,k.gridX,k.gridY,k.blockX,count(*),sum(k.end-k.start)/1e6
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
            WHERE s.value IN ('packedHead','fill','loadPackedBank','rowDown','jointPanel','packInputs','copyPlanes','Kernel2','splitKreduce_kernel')
            OR s.value LIKE 'ampere_s16816gemm_bf16%' GROUP BY 1,2,3,4 ORDER BY 6 DESC"""))
        print("head and traffic kernels",tag)
        for row in rows:
            print(*row)
        assert sum(n for name,x,y,b,n,t in rows if name=="packedHead" and x==8192)==(4 if arm=="64" else 0)
        keys = {("Kernel2",8,16,128),("splitKreduce_kernel",1024,1,32)} if arm == "ref" else {
            ("packInputs",4,7,128),("packedHead",8192,1,128)}
        head = [(n,t) for name,x,y,b,n,t in rows if (name,x,y,b) in keys]
        assert [n for n,t in head]==[4,4]
        copies = [(n,t) for name,x,y,b,n,t in rows if name=="copyPlanes"]
        assert sum(n for n,t in copies)==320
        print("draft output ms",sum(t for n,t in head),"expert plane copies ms",sum(t for n,t in copies))
        db.close()


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    mode,=sys.argv[1:]
    if mode=="saved":
        audit(list(saved),sizes=saved)
    elif mode=="fixed":
        audit(base+live)
    elif mode=="agent":
        audit(["agent25-multi","agent26-share"],True)
    elif mode=="cursor":
        cursor("agent26-cursor-live")
    elif mode=="traces":
        traces()
    else:
        raise ValueError(mode)
