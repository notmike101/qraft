"""Profile a full fixed reply and a late coding follow-up at occupied context."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from time import sleep

from mail251 import memory
from profile238 import summary
from session59 import NSYS, idle

EXE=Path("build/q5m258/spec150.exe")
REF="0af68d0b5247e2ecad4e607dc53b5a6d1188e036c725332cb0427aabdd4c0b78"


def child(base,args,index,exe=EXE):
    with base.with_suffix(".out").open("xb") as out,base.with_suffix(".err").open("xb") as err:
        with subprocess.Popen([exe,*args],stdout=out,stderr=err,stdin=subprocess.PIPE) as proc:
            proc.stdin.write(b"next\n"*index)
            proc.stdin.close()
            while proc.poll() is None:
                if memory()<16*2**30:
                    proc.terminate()
                    raise RuntimeError("host RAM guard")
                sleep(.25)
            assert proc.returncode==0,proc.returncode


def check(base,folder,case,index):
    err=base.with_suffix(".err").read_text().splitlines()
    control=(folder/"log.txt").read_text().splitlines()
    assert all(k in err for k in ("age_on_append=1","prompt_gdn_q6=1","panel_gdn_q6=1"))
    for k in ("generated_ids ","cached=","agent_done=","widths_123468 ","prompt_ids ","kv_misses="):
        assert [s for s in err if s.startswith(k)]==[s for s in control if s.startswith(k)][:index+1],k
    def fields(lines):
        return [dict(re.findall(r"(\w+)=([0-9.]+)",s)) for s in lines if s.startswith("run=")]
    rows=fields(err)
    assert len(rows)==index+1
    for r,c in zip(rows,fields(control)):
        assert int(r["free"])>=640*2**20
        for k in ("run","visible","eos","rounds","accepted","proposals","rollbacks","fallbacks"):
            assert r[k]==c[k],k
    assert f"profile_reply={index} rounds="+rows[-1]["rounds"] in err
    summary(base,folder,case,index+1)


def main(case,action,*options):
    index={"fixed":0,"cache":3}[case]
    assert options in ((),("split",),("base",))
    if options:
        arm,=options
        exe=Path("build/q5m263/spec150.exe")
        base=Path("profiles")/f"v263-{case}-{arm}"
        folder=Path("results")/f"{arm}263-{case}-a"
        ref="5f0f3a1457fe3bf26cc9e72720ad23bba7ecc5b707f6e7c80b8c9b4f7ae0654f"
    else:
        exe,ref=EXE,REF
        base=Path("profiles")/("v258-"+case)
        folder=Path("results")/f"fade250-{case}-a"
    source=json.loads((folder/"identity.json").read_text())
    assert source["sha256"]==ref and source["code"]==0
    args=source["args"][1:]+["--profile","--profile-reply",str(index)]
    if case=="fixed":
        assert "--runs" not in args
        args+=["--runs","1"]
    else:
        assert args[args.index("--runs")+1]=="4"
    if action=="report":
        if options:
            err=base.with_suffix(".err").read_text().splitlines()
            assert base.with_suffix(".log").read_text(errors="replace").splitlines()[0]==ref
            assert "kv_protect_hits=1" in err and f"overlap_cold_down={int(arm=='split')}" in err
            assert f"paged_prompt_tokens={150000 if case=='fixed' else 192000}" in err
        check(base,folder,case,index)
    elif action=="child":
        child(base,args,index,exe)
    elif action=="capture":
        assert not list(base.parent.glob(base.name+".*"))
        assert shutil.disk_usage(".").free>44*2**30 and memory()>64*2**30
        root=Path(os.environ["QRAFT_DYNAMIC35_ROOT"])
        assert root.name=="e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda"
        assert (root/"UD-Q5_K_M").is_dir() and (root/"UD-Q5_K_XL").is_dir()
        os.environ.update(QRAFT_PLE_MODE="mapped",QRAFT_Q8_PANEL_HEAD="1",QRAFT_Q6_PANEL="1",
                          QRAFT_Q6_PROMPT="1",QRAFT_AGE_ON_APPEND="1")
        if options:
            assert sha256(exe.read_bytes()).hexdigest()==ref
            os.environ.update(QRAFT_KV_PROTECT_HITS="1",QRAFT_KV_WINDOW_TOKENS="192000",
                              QRAFT_OVERLAP_COLD_DOWN=str(int(arm=="split")))
        idle()
        with base.with_suffix(".log").open("xb") as log:
            log.write((sha256(exe.read_bytes()).hexdigest()+"\n").encode())
            log.flush()
            subprocess.run([NSYS,"profile","--sample=none","--cpuctxsw=none","--cuda-graph-trace=node",
                            "--capture-range=cudaProfilerApi","--capture-range-end=stop",
                            "--cuda-flush-interval=50","-t","cuda,nvtx","-o",base,
                            sys.executable,__file__,case,"child",*options],stdout=log,stderr=subprocess.STDOUT,
                           stdin=subprocess.DEVNULL,check=True)
            subprocess.run([NSYS,"export","--type","sqlite","-o",base.with_suffix(".sqlite"),
                            base.with_suffix(".nsys-rep")],stdout=log,stderr=subprocess.STDOUT,check=True)
    else:
        raise ValueError(action)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    main(*sys.argv[1:])
