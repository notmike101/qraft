"""Check Q5 speed-bound replay at exactly the same third-turn prefix."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from agent_cases import cache_feedback
from storage226 import save


def compare():
    root = Path("results")
    ref = root / "ref235-bound"
    ctl = root / "q233-cache-a"
    log = (ref / "log.txt").read_text()
    assert "tokens turn-2 qraft=196348 llama=196348 matched=196348" in log
    assert "prefill pos=196348 " in log
    done, = re.findall(r"done pos=(\d+) elapsed=\S+ min_free=(\d+)",log)
    assert int(done[1])>=640*2**20
    with (ref/"draws.csv").open() as f:
        rows=list(csv.DictReader(f))
    sampled=[int(r["reference"]) for r in rows]
    stops=(248044,248046)
    eos=sampled[-1] in stops
    visible=sampled[:-1] if eos else sampled
    assert (eos or len(visible)==1536) and not set(stops).intersection(visible)
    assert int(done[0])==196348+len(visible)
    native=[s.split()[1:] for s in (ctl/"log.txt").read_text().splitlines() if s.startswith("generated_ids ")]
    actual=list(map(int,native[2]))
    assert len(actual)==1536
    assert all(int(r["qraft"])==actual[i] and int(r["step"])==i for i,r in enumerate(rows))
    common=next((i for i,(a,b) in enumerate(zip(sampled,actual)) if a!=b),min(len(sampled),len(actual)))
    for name,ids,stop,answer in (("Qraft",actual,False,ctl/"answer-2.txt"),
                                 ("b12973",visible,eos,ref/"answer.txt")):
        feedback,_=cache_feedback(2,answer.read_text(encoding="utf8"),root)
        checks=feedback["checks"]
        if name=="Qraft":
            assert checks==json.loads((ctl/"checks.json").read_text())[2]["checks"]
        yield dict(engine=name,input=196348,seed=18,shared_visible=common,first=ids[0],visible=len(ids),
                   eos=int(stop),passed=int(feedback["passed"]),**{k:int(v) for k,v in checks.items()},
                   ids_sha256=sha256(" ".join(map(str,ids)).encode()).hexdigest(),
                   answer_sha256=sha256(answer.read_bytes()).hexdigest())


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    save("benchmarks/v235-bound.csv",list(compare()))
