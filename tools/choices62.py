"""Collect private, post-turn proposal records. These are never timed results."""
import json
from pathlib import Path
import subprocess
import sys

from opening58 import digest, process, signatures
from session59 import idle
from trials61 import BINARY, validate

REF = {"agent":"agent61-cache-down61", "fixed":"v61-down61"}
ROOT = Path("results")
EXE = Path("build/ranks62/spec150.exe")


def capture(case):
    idle()
    assert case in REF and EXE.is_file()
    agent = case=="agent"
    label = REF[case]
    validate(label,agent,True)
    old, ref = process(label)
    assert ref["sha256"]==BINARY
    out = ROOT/("v62-audit-"+case)
    out.mkdir()
    args = [str(EXE),*ref["args"][1:],"--audit-draws",str(out/"draws.csv"),
            "--audit-choices",str(out/"proposals.bin")]
    identity = dict(args=args,sha256=digest(EXE.read_bytes()),reference=label)
    with (out/"out.txt").open("xb") as f,(out/"log.txt").open("xb") as err:
        idle()
        child = subprocess.Popen(args,stdout=f,stderr=err,stdin=subprocess.PIPE)
        identity["pid"] = child.pid
        child.communicate(input=b"next\n"*3 if agent else b"")
        identity["code"] = child.returncode
        (out/"identity.json").write_text(json.dumps(identity,indent=2))
        assert child.returncode==0
    compare(case)


def compare(case):
    old, ref = process(REF[case])
    out, meta = process("v62-audit-"+case)
    assert meta["reference"]==REF[case] and ref["sha256"]==BINARY
    assert meta["args"][1:]==[*ref["args"][1:],"--audit-draws",str(out/"draws.csv"),
                              "--audit-choices",str(out/"proposals.bin")]
    assert (out/"out.txt").read_bytes()==(old/"out.txt").read_bytes()
    for key in ("generated_ids ","agent_done=","cached=","widths_123468 ","bank_steps=",
                "kv_misses=","expert_cache ","future_sweep ","sweep_space="):
        assert signatures(out,key)==signatures(old,key),key
    def requests(path):
        for row in signatures(path,"run="):
            values = dict(v.split("=") for v in row.split())
            assert int(values["free"])>=640*2**20
            yield tuple(values[k] for k in ("seed","visible","eos","rounds","proposals","accepted","rollbacks"))
    assert list(requests(out))==list(requests(old))
    print(case,"matched IDs, bytes, stops, widths, accepts, rollbacks and transfers",meta["sha256"])


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if len(sys.argv)==3 and sys.argv[1]=="capture":
        capture(sys.argv[2])
    else:
        assert len(sys.argv)==1
        for case in REF:
            compare(case)
