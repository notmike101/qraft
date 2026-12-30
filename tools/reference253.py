"""Independent quality screen, without Qraft execution or constrained decoding."""
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from fetch224 import digest
from fetch236 import shards
from holdout import feedback
from layout224 import REVISION
from mail248 import stats, stops
from session59 import idle
from storage226 import save

exe=Path("build/ref253.exe")
binary="ea61d59ef02e769c98adf4b00c37cae41610165d01dfc271e5d3c63254dd6c6d"
runtime=Path("C:/ninfer-all/runtime/llama-b12973-cuda13.5-qwen4")
first,ple=shards("UD-Q5_K_S")
shared=shards("UD-Q5_K_XL")[1]
assert ple["lfs"]["sha256"]==shared["lfs"]["sha256"]
cases={"mail":("q247-mail-a",195398,16,"result-9"),"bound":("q237-cache-a",196375,18,"turn-2"),
       "review":("q254-cache-a",192574,16,"result-6")}


def run(case):
    root=Path(os.environ["QRAFT_DYNAMIC35_ROOT"])
    assert root.name==REVISION and digest(exe)==binary
    a,b=(root/item["rfilename"] for item in (first,shared))
    assert a.stat().st_size==first["size"] and b.stat().st_size==ple["size"]
    assert digest(a)==first["lfs"]["sha256"] and digest(b)==ple["lfs"]["sha256"]
    base=Path("results")/cases[case][0]
    dest=Path("results")/("ref253b-"+case)
    env=dict(os.environ)
    env.pop("QRAFT_AUDIT_STEP",None)
    if case=="mail":
        env["QRAFT_AUDIT_STEP"]="44"
    idle()
    dest.mkdir()
    with (dest/"log.txt").open("xb") as log:
        subprocess.run([exe,runtime,a,str(base)+"-inputs",base,case,dest,"2048",b],
                       stdout=log,stderr=subprocess.STDOUT,env=env,check=True)


def read(case):
    label,n,seed,last=cases[case]
    folder=Path("results")/("ref253b-"+case)
    log=(folder/"log.txt").read_text()
    assert f"tokens {last} qraft={n} llama={n} matched={n}" in log
    end,elapsed,free=re.search(r"done pos=(\d+) elapsed=(\S+) min_free=(\d+)",log).groups()
    assert int(free)>=640*2**20
    with (folder/"draws.csv").open() as f:
        draws=list(csv.DictReader(f))
    assert all(int(r["step"])==i for i,r in enumerate(draws))
    tokens=[int(r["reference"]) for r in draws]
    eos=tokens[-1] in stops
    ids=tokens[:-1] if eos else tokens
    assert not set(ids)&stops and (eos or len(ids)==1536) and int(end)==n+len(ids)
    answer=folder/"answer.txt"
    fields=dict(case=case,revision=REVISION,first_sha256=first["lfs"]["sha256"],ple_sha256=ple["lfs"]["sha256"],
                driver=binary,history=label,seed=seed,prompt_tokens=n,visible=len(ids),eos=eos,
                min_free_bytes=free,reference_seconds=elapsed,answer_sha256=digest(answer),
                ids_sha256=sha256(json.dumps(ids).encode()).hexdigest(),mail_pass="",shared_prefix="",
                p_stop_44="",chosen_44="")
    if case=="mail":
        verdict,_=feedback("mail",0,answer.read_text(encoding="utf8"))
        fields["mail_pass"]=verdict["passed"]
        fields["shared_prefix"]=next((i for i,r in enumerate(draws) if r["qraft"]!=r["reference"]),len(ids))
        if len(tokens)>44:
            boundary=stats(folder/"step.f32","b12973",44,tokens[44])
            fields.update(p_stop_44=boundary["p_stop"],chosen_44=tokens[44])
    return fields


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    if len(sys.argv)>1:
        case=sys.argv[1]
        run(case)
        print(read(case))
    else:
        save("benchmarks/v253-reference.csv",[read(case) for case in ("mail","bound")])
