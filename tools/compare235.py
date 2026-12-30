"""Check Q5 speed-bound replay at exactly the same third-turn prefix."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from agent_cases import cache_feedback
from storage226 import save


def compare(medium=False):
    root = Path("results")
    prefix = 196375 if medium else 196348
    ref = root / ("ref241-bound" if medium else "ref235-bound")
    ctl = root / ("q237-cache-a" if medium else "q233-cache-a")
    log = (ref / "log.txt").read_text()
    assert f"tokens turn-2 qraft={prefix} llama={prefix} matched={prefix}" in log
    assert f"prefill pos={prefix} " in log
    done, = re.findall(r"done pos=(\d+) elapsed=\S+ min_free=(\d+)",log)
    assert int(done[1])>=640*2**20
    with (ref/"draws.csv").open() as f:
        rows=list(csv.DictReader(f))
    sampled=[int(r["reference"]) for r in rows]
    stops=(248044,248046)
    eos=sampled[-1] in stops
    visible=sampled[:-1] if eos else sampled
    assert (eos or len(visible)==1536) and not set(stops).intersection(visible)
    assert int(done[0])==prefix+len(visible)
    native=[s.split()[1:] for s in (ctl/"log.txt").read_text().splitlines() if s.startswith("generated_ids ")]
    actual=list(map(int,native[2]))
    with (ctl/"turns.csv").open() as f:
        turn=list(csv.DictReader(f))[2]
    assert int(turn["input"])==prefix and len(actual)==int(turn["visible"])
    assert turn["eos"] in ("False","True")
    native_eos=turn["eos"]=="True"
    assert native_eos==medium
    assert len(actual)==(1324 if medium else 1536)
    assert all(int(r["qraft"])==(actual[i] if i<len(actual) else -1)
               and int(r["step"])==i for i,r in enumerate(rows))
    common=next((i for i,(a,b) in enumerate(zip(sampled,actual)) if a!=b),min(len(sampled),len(actual)))
    for name,ids,stop,answer in (("Qraft",actual,native_eos,ctl/"answer-2.txt"),
                                 ("b12973",visible,eos,ref/"answer.txt")):
        feedback,_=cache_feedback(2,answer.read_text(encoding="utf8"),root)
        checks=feedback["checks"]
        if name=="Qraft":
            assert checks==json.loads((ctl/"checks.json").read_text())[2]["checks"]
        yield dict(engine=name,input=prefix,seed=18,shared_visible=common,first=ids[0],visible=len(ids),
                   eos=int(stop),passed=int(feedback["passed"]),**{k:int(v) for k,v in checks.items()},
                   ids_sha256=sha256(" ".join(map(str,ids)).encode()).hexdigest(),
                   answer_sha256=sha256(answer.read_bytes()).hexdigest())


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    if sys.argv[1:] not in ([],["--medium"]):
        raise SystemExit("compare235.py [--medium]")
    medium="--medium" in sys.argv
    checks=list(compare(medium))
    save("benchmarks/v241-bound.csv" if medium else "benchmarks/v235-bound.csv",checks)
    if medium:
        with Path("results/ref241-bound/draws.csv").open() as f:
            draws=list(csv.DictReader(f))
        # Compare logits only through the first difference in sampled IDs.
        save("benchmarks/v241-prefix.csv",draws[:checks[0]["shared_visible"]+1])
