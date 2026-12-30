"""Same-weight Qraft versus llama.cpp. Logit metrics only at shared history."""
from pathlib import Path
import csv
import hashlib
import json
import re
import sys
import numpy as np
from agent_cases import cache_feedback

base = Path("results")
cases = {
    "opening":("ref230-open","q232-review","q225-cache-a",0,1536),
    "handoff":("ref232-handoff","q232-review","q225-cache-a",3,1536),
    "fixed":("ref232-fixed","q232-fixed","q225-fixed-a",3,512),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def lines(folder,key):
    return [s for s in (folder/"log.txt").read_text().splitlines() if s.startswith(key)]


def audit(name,prior):
    live = base/name
    assert json.loads((live/"identity.json").read_text())["code"]==0
    assert (live/"out.txt").read_bytes()==(base/prior/"out.txt").read_bytes()
    generated = lines(live,"generated_ids ")
    assert generated==lines(base/prior,"generated_ids ")
    runs = lines(live,"run=")
    assert len(runs)==len(generated)==(6 if name.endswith("fixed") else 4)
    for i,(answers,stats) in enumerate(zip(generated,runs)):
        row = dict(re.findall(r"(\w+)=([\d.]+)",stats))
        path = base/(name+"-audit")/str(16+i)
        check = read(path.with_suffix(".csv"))
        emitted = list(map(int,answers.split()[1:]))
        assert len(check)==len(emitted)+int(row["eos"])
        assert all(r["qraft"]==r["reference"] for r in check)
        assert [int(r["qraft"]) for r in check[:len(emitted)]]==emitted
        assert int(row["free"])>=640*2**20
        if int(row["eos"]):
            assert int(check[-1]["qraft"]) in (248044,248046)
        yield dict(run=name,turn=i,seed=16+i,visible=len(emitted),eos=row["eos"],draws=len(check),
                   min_free_sample=row["free"],first_logits=digest(path.with_suffix(".f32")),
                   draw_path=digest(path.with_suffix(".csv")),rendered=digest(live/"out.txt"))


def first_draw_stats(v,choice):
    # Both drivers use FP32 logit differences, then double weights.
    scores = v.astype(np.float32)
    order = np.argsort(-scores)[:20]
    probs = np.exp((scores[order]-scores[order[0]]).astype(float))
    cut = .95*sum(probs)
    k = 0
    while cut>0 and k<20:
        cut -= probs[k]
        k += 1
    j = list(order).index(int(choice))
    assert j<k
    return j+1,k,sum(probs[:j])/sum(probs[:k]),sum(probs[:j+1])/sum(probs[:k])


def matched(name):
    ref,live,prior,i,limit = cases[name]
    root = base/ref
    assert len(lines(root,"done pos="))==1
    check = read(root/"draws.csv")
    refids = [int(x["reference"]) for x in check]
    eos = refids[-1] in (248044,248046)
    assert eos or len(refids)==limit
    seed = str(16+i)
    turn = base/(live+"-audit")/seed
    native = read(turn.with_suffix(".csv"))
    ids = [int(r["qraft"]) for r in native]
    common = next((j for j,(x,y) in enumerate(zip(ids,refids)) if x!=y),min(len(ids),len(refids)))
    a,b = [np.fromfile(path,np.float32).astype(float) for path in (turn.with_suffix(".f32"),root/"first.f32")]
    assert a.shape==b.shape==(248320,) and np.isfinite(a).all() and np.isfinite(b).all()
    def order(v):
        return np.argsort(-v)[:20]
    def prob(v):
        p = np.exp(v-v.max())
        return p/p.sum()
    q,l = order(a),order(b)
    assert int(native[0]["top1"])==q[0] and int(check[0]["top1"])==l[0]
    cues = ""
    if name!="fixed":
        outcome,_ = cache_feedback(i,(root/"answer.txt").read_text(encoding="utf8",errors="replace"),base)
        cues = " ".join(k for k,v in outcome["checks"].items() if not v) or "all_pass"
    qr,qk,lo,hi = first_draw_stats(a,ids[0])
    lr,lk,low,high = first_draw_stats(b,refids[0])
    assert qk==int(native[0]["k"]) and lk==int(check[0]["k"])
    assert max(lo,low)<min(hi,high)
    last = lines(root,"prefill pos=")[-1]
    complete, = lines(root,"done pos=")
    prompt = int(re.search(r"pos=(\d+)",last)[1])
    assert prompt==dict(opening=192574,handoff=197339,fixed=150000)[name]
    assert int(re.search(r"pos=(\d+)",complete)[1])==prompt+len(refids)-int(eos)
    return dict(case=name,seed=16+i,input_tokens=prompt,reference_batch=256 if name=="opening" else 2048,
                reference_prefill_s=re.search(r"seconds=([\d.]+)",last)[1],
                reference_elapsed_s=re.search(r"elapsed=([\d.]+)",complete)[1],
                reference_min_free_bytes=re.search(r"min_free=(\d+)",complete)[1],
                reference_draws=len(refids),reference_eos=int(eos),
                reference_visible=len(refids)-int(eos),native_draws=len(ids),shared_ids=common,
                reference_first=refids[0],native_first=ids[0],top1_native=q[0],top1_reference=l[0],
                qraft_rank=qr,qraft_k=qk,qraft_cdf_start=lo,qraft_cdf_end=hi,
                reference_rank=lr,reference_k=lk,reference_cdf_start=low,reference_cdf_end=high,
                overlap20=len(set(q)&set(l)),rmse=np.sqrt(np.mean((a-b)**2)),corr=np.corrcoef(a,b)[0,1],
                total_variation=.5*abs(prob(a)-prob(b)).sum(),missing_reference_cues=cues,
                native_logits=digest(turn.with_suffix(".f32")),reference_logits=digest(root/"first.f32"),
                reference_path=digest(root/"draws.csv"),reference_bytes=digest(root/"answer.txt"))


def write(path,rows):
    with open(path,"x",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    if sys.argv[1:]==["export"]:
        rows = [*audit("q232-review","q225-cache-a"),*audit("q232-fixed","q225-fixed-a")]
        comparisons = [matched(c) for c in cases]
        write("benchmarks/v232-draws.csv",rows)
        write("benchmarks/v232-comparisons.csv",comparisons)
    else:
        for c in sys.argv[1:]:
            print(matched(c))
