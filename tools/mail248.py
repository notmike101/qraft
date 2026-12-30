"""Matched same-prompt stopping audit. Never steer or truncate generation."""
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from array import array
from ctypes import c_float

from holdout import feedback
from session59 import idle
from storage226 import save
from qualification234 import opening

root=Path("results")
ref=root/"ref248-mail"
legacy=root/"q248-legacy"
oldexe=Path("build/oldaudit248/spec150.exe")
act=root/"q248-native"
exe=Path("build/audit248/spec150.exe")
base=root/"q247-mail-a"
old=root/"q223-mail-223-a-full"
stops={248044,248046}


def launch(use_old=False):
    idle()
    assert os.environ["QRAFT_AUDIT_STEP"]=="44"
    folder,program,fixture=(legacy,oldexe,old) if use_old else (act,exe,base)
    assert Path(os.environ["QRAFT_AUDIT_ROOT"])==folder
    info=json.loads((fixture/"identity.json").read_text())
    assert info["sha256"]==("371b7c085d2bc6875e6191957120485495b402b712090001766f1739057b5cc0" if use_old else
                            "1ce9893759824491fb2dea28667d2f0ffa7ddb923ebea8864bbe440f46545585")
    args=info["args"][1:]
    assert args[args.index("--runs")+1]=="4"
    args[args.index("--runs")+1]="1"
    folder.mkdir()
    with (folder/"log.txt").open("xb") as log,(folder/"answer.txt").open("xb") as out:
        subprocess.run([program,*args],input=b"",stdout=out,stderr=log,check=True)


def ids(folder):
    log=(folder/"log.txt").read_text().splitlines()
    assert "cached=0 evaluated=195398" in log
    return list(map(int,next(l for l in log if l.startswith("generated_ids ")).split()[1:]))


def stats(file,engine,step,chosen):
    logits=array("f")
    with file.open("rb") as f:
        logits.fromfile(f,248320)
        assert not f.read(1)
    order=sorted(range(len(logits)),key=logits.__getitem__,reverse=True)
    weights=[math.exp(c_float(logits[i]-logits[order[0]]).value) for i in order[:20]]
    rem=0.
    for w in weights:
        rem+=w
    rem*=.95
    k=0
    while rem>0:
        rem-=weights[k]
        k+=1
    p={idx:w/sum(weights[:k]) for idx,w in zip(order,weights[:k])}
    assert chosen in p
    return dict(engine=engine,step=step,top1=order[0],chosen=chosen,k=k,
                p_stop=sum(p.get(i,0) for i in stops),p_chosen=p[chosen],
                stop_rank=min(order.index(idx)+1 for idx in stops),
                stop_logit=max(logits[i] for i in stops),best_logit=logits[order[0]],
                row_sha256=sha256(file.read_bytes()).hexdigest())


def compare():
    assert opening(old.name)==opening(base.name)
    previous=ids(old)
    medium=ids(base)
    assert len(previous)==44 and len(medium)==431 and previous==medium[:44]
    assert ids(legacy)==previous and ids(act)==medium
    assert (legacy/"answer.txt").read_bytes().replace(b"\r\n",b"\n").strip()==(old/"answer-0.txt").read_bytes().replace(b"\r\n",b"\n").strip()
    for folder in (legacy,act):
        log=(folder/"log.txt").read_text()
        assert "min_free_vram_mib=640 min_free_ram_mib=16384" in log
        run,=re.findall("^run=0 .*",log,re.M)
        assert "seed=16" in run and "eos=1" in run and int(re.search(r"free=(\d+)",run)[1])>=640*2**20
    assert all(k in (act/"log.txt").read_text() for k in
               ("prompt_gdn_q6=1","panel_gdn_q6=1","panel_head_q8=1","cold_gate=2"))
    assert (act/"answer.txt").read_bytes().replace(b"\r\n",b"\n").strip()==(base/"answer-0.txt").read_bytes().replace(b"\r\n",b"\n").strip()
    baseline=list(csv.DictReader((legacy/"16.csv").open()))
    assert all(r["reference"]==r["qraft"] and int(r["step"])==i for i,r in enumerate(baseline))
    assert [int(r["qraft"]) for r in baseline[:-1]]==previous and int(baseline[-1]["qraft"]) in stops
    native=list(csv.DictReader((act/"16.csv").open()))
    other=list(csv.DictReader((ref/"draws.csv").open()))
    assert all(r["reference"]==r["qraft"] and int(r["step"])==i for i,r in enumerate(native))
    assert all(int(r["step"])==i and int(r["qraft"])==(medium[i] if i<len(medium) else -1)
               for i,r in enumerate(other))
    reference=[int(r["reference"]) for r in other]
    sampled=[int(r["qraft"]) for r in native]
    assert sampled[:-1]==medium and sampled[-1] in stops
    log=(ref/"log.txt").read_text()
    assert "tokens result-9 qraft=195398 llama=195398 matched=195398" in log
    n,free=re.findall(r"done pos=(\d+) elapsed=\S+ min_free=(\d+)",log)[0]
    eos=reference[-1] in stops
    visible=reference[:-1] if eos else reference
    assert int(n)==195398+len(visible) and int(free)>=640*2**20
    assert eos or len(visible)==1536
    assert not set(visible)&stops
    common=next((i for i,(a,b) in enumerate(zip(sampled,reference)) if a!=b),min(len(sampled),len(reference)))
    rows=[]
    for label,answer,tokens,stop in [("v223",old/"answer-0.txt",previous,True),
                                    ("Q5_K_M",base/"answer-0.txt",medium,True),
                                    ("b12973",ref/"answer.txt",visible,eos)]:
        verdict,_=feedback("mail",0,answer.read_text(encoding="utf8"))
        rows.append(dict(engine=label,opening=opening(base.name),visible=len(tokens),eos=stop,
                         passed=verdict["passed"],same_first_44=tokens[:44]==previous,
                         ids_sha256=sha256(" ".join(map(str,tokens)).encode()).hexdigest(),
                         answer_sha256=sha256(answer.read_bytes()).hexdigest()))
        print(label,len(tokens),stop,verdict["passed"],tokens[:44]==previous)
    print("matched draws",common,"reference min free",free)
    metrics=[]
    for s in [0,44]:
        metrics.append(stats(legacy/("16-step.f32" if s else "16.f32"),"v223",s,int(baseline[s]["qraft"])))
        metrics.append(stats(act/("16-step.f32" if s else "16.f32"),"Q5_K_M",s,sampled[s]))
        if s<=common and s<len(reference):
            metrics.append(stats(ref/("step.f32" if s else "first.f32"),"b12973",s,reference[s]))
    for record in metrics:
        table={"v223":baseline,"Q5_K_M":native,"b12973":other}[record["engine"]]
        logged=table[record["step"]]
        assert int(logged["k"])==record["k"] and int(logged["top1"])==record["top1"]
        record["prior_multi"]=sum(int(row["k"])>1 for row in table[:record["step"]])
    save("benchmarks/v248-mail.csv",rows)
    save("benchmarks/v248-boundary.csv",metrics)
    save("benchmarks/v248-legacy.csv",baseline)
    save("benchmarks/v248-audit.csv",native)
    save("benchmarks/v248-draws.csv",other)


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["launch"],["old"],["compare"]):
        raise SystemExit("mail248.py launch|old|compare")
    if sys.argv[1]=="compare":
        compare()
    else:
        launch(sys.argv[1]=="old")
