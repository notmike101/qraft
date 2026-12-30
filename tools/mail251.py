"""Isolate the mail opening. No result here changes the unconstrained rubric."""
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from holdout import feedback
from mail248 import ids
from session59 import idle
from storage226 import save

root = Path("results")
base = root/"q247-mail-a"
exe = Path("build/q5m251/spec150.exe")
# The caller supplies the tool name and parameter keys, never the answers.
shape = '{"tool":"inspect_message","module":?,"method":?,"decoder":?}'


def memory():
    status = (ctypes.c_ulonglong*8)()
    status[0] = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return status[2]


def run(mode,*,binary=exe,label=None):
    assert mode in ("plain","tool","one")
    idle()
    info=json.loads((base/"identity.json").read_text())
    assert info["sha256"]=="1ce9893759824491fb2dea28667d2f0ffa7ddb923ebea8864bbe440f46545585"
    args=info["args"][1:]
    i=args.index("--runs")+1
    assert args[i]=="4"
    args[i]="1"
    env=dict(os.environ)
    env.pop("QRAFT_TOOL_SHAPE",None)
    if mode=="one":
        # Keep intermediate graph support and make any wider batch strictly
        # dominated under the existing 250 tok/s marginal cost rule.
        args[args.index("--width-ms")+1]="8,100,100,100,100,100"
        assert args[args.index("--marginal-rate")+1]=="250"
    if mode!="plain":
        env["QRAFT_TOOL_SHAPE"]=shape
    free=memory()
    assert free>64*2**30
    dest=root/(label or "q251-"+mode)
    dest.mkdir()
    start=time.monotonic()
    with (dest/"log.txt").open("xb") as log,(dest/"answer.txt").open("xb") as answer:
        proc=subprocess.Popen([binary,*args],stdin=subprocess.DEVNULL,stdout=answer,stderr=log,env=env)
        while proc.poll() is None:
            free=min(free,memory())
            if free<16*2**30:
                proc.terminate()
                proc.wait()
                raise RuntimeError("RAM guard")
            time.sleep(.25)
    record=dict(mode=mode,sha256=sha256(binary.read_bytes()).hexdigest(),code=proc.returncode,
                wall_s=time.monotonic()-start,min_available_GiB=free/2**30)
    (dest/"info.json").write_text(json.dumps(record))
    assert proc.returncode==0
    return result(mode,label=label)


def result(mode,*,label=None):
    dest=root/(label or "q251-"+mode)
    data=json.loads((dest/"info.json").read_text())
    log=(dest/"log.txt").read_text()
    assert data["code"]==0 and data["mode"]==mode
    assert all(x in log.splitlines() for x in ("age_on_append=0","prompt_gdn_q6=1","panel_gdn_q6=1"))
    line,=[s for s in log.splitlines() if s.startswith("run=")]
    fields=dict(re.findall(r"(\w+)=([\d.]+)",line))
    tokens=ids(dest)
    assert fields["seed"]=="16" and len(tokens)==int(fields["visible"]) and int(fields["free"])>=640*2**20
    answer=(dest/"answer.txt").read_text(encoding="utf8")
    verdict,_=feedback("mail",0,answer)
    passed=verdict["passed"]
    mask=ready=""
    if mode=="plain":
        assert tokens==ids(base) and not passed and fields["eos"]=="1"
        assert answer==(root/"q248-native"/"answer.txt").read_text(encoding="utf8")
        assert "tool_complete=" not in log
    else:
        mask,ready=re.search(r"tool_complete=1 mask_ms=([\d.]+) ready_ms=([\d.]+)",log).groups()
        obj=json.loads(answer)
        assert fields["eos"]=="0" and list(obj)==["tool","module","method","decoder"]
        assert obj["tool"]=="inspect_message" and all(isinstance(v,str) for v in obj.values())
    if mode=="one":
        assert fields["proposals"]=="0" and fields["rollbacks"]=="0"
        assert tokens==ids(root/"q251-tool")
        assert (dest/"answer.txt").read_bytes()==(root/"q251-tool"/"answer.txt").read_bytes()
    return dict(**data,**fields,passed=passed,prefill_ms=re.search(r"prefill_ms=([\d.]+)",log)[1],
                mask_ms=mask,ready_ms=ready,ids_sha256=sha256(json.dumps(tokens).encode()).hexdigest(),
                bytes_sha256=sha256((dest/"answer.txt").read_bytes()).hexdigest())


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    if len(sys.argv)>1:
        if sys.argv[1]=="compare":
            save("benchmarks/v251-scalar.csv",[result("one")])
        else:
            print(run(sys.argv[1]))
    else:
        rows=[result(mode) for mode in ("plain","tool")]
        assert len({r["sha256"] for r in rows})==1
        save("benchmarks/v251-mail.csv",rows)
