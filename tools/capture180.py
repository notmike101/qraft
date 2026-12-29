"""Capture v179 fixed sessions without changing the normal target or draft sequence."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

from isa179 import BINARY, NATIVE, check
from opening58 import B, digest, process, read, signatures
from session59 import NSYS, idle
from trials179 import PAIRS
from trials62 import validate

LABELS = ("v147-keep179","v179-parity179")


def paths(arm):
    return Path(f"profiles/v180-fixed-{arm}"),Path(f"build/v4-v180-fixed-{arm}.exe")


def options(arm):
    _,ref = process(LABELS[0])
    _,meta = process(LABELS[arm])
    args = meta["args"][1:]
    assert args==ref["args"][1:]+(["--parity-prompt"] if arm else [])
    assert "--fresh" in args and "--eight-chunks" in args and meta["sha256"]==BINARY
    return args


def validate_output(arm):
    base,exe = paths(arm)
    root,_ = process(LABELS[arm])
    assert digest(exe.read_bytes())==BINARY
    assert json.loads(base.with_suffix(".args").read_bytes())==options(arm)
    # The fixed launcher saves Windows text. This child redirects raw stdout.
    raw = base.with_suffix(".txt").read_bytes()
    assert b"\r" not in raw and raw.replace(b"\n",b"\r\n")== (root/"out.txt").read_bytes()
    log = base.with_suffix(".err").read_text().splitlines()
    for key in ("prompt_ids ","generated_ids ","cached=","widths_123468 ","bank_steps=","kv_misses=",
                "expert_cache ","min_free_vram_mib=","eight_chunks=","parity_prompt="):
        assert [s for s in log if s.startswith(key)]==signatures(root,key),key
    assert [s for s in log if s.startswith("cached=")]==(
        ["cached=0 evaluated=150000"]+["cached=150000 evaluated=0"]*5)
    ref = [r for r in read(B/"v179-trials.csv") if r["label"]==LABELS[arm]]
    runs = [dict(x.split("=") for x in s.split()) for s in log if s.startswith("run=")]
    assert len(runs)==len(ref)==6
    for i,(a,b) in enumerate(zip(runs,ref,strict=True)):
        assert int(a["run"])==i and int(a["free"])>=640*2**20
        assert all(a[k]==b[k] for k in ("seed","visible","eos","rounds","proposals","accepted","rollbacks","fallbacks"))
    return runs


def capture(arm):
    base,exe = paths(arm)
    assert not exe.exists() and not list(base.parent.glob(base.name+".*"))
    check()
    validate(LABELS[arm],False,bool(arm),PAIRS)
    idle()
    assert digest(NATIVE.read_bytes())==BINARY
    shutil.copy2(NATIVE,exe)
    base.with_suffix(".args").write_text(json.dumps(options(arm)))
    with base.with_suffix(".log").open("xb") as out:
        subprocess.run([NSYS,"profile","--sample=none","--cpuctxsw=none","--cuda-graph-trace=node",
                        "--cuda-flush-interval=50","-t","cuda,nvtx","-o",base,
                        sys.executable,__file__,"child",str(arm)],check=True,
                       stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT)
    validate_output(arm)
    with base.with_suffix(".export").open("xb") as out:
        subprocess.run([NSYS,"export","--type","sqlite","-o",base.with_suffix(".sqlite"),
                        base.with_suffix(".nsys-rep")],stdout=out,stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=3 or sys.argv[1] not in ("capture","child") or sys.argv[2] not in ("0","1"):
        raise SystemExit("Enable assertions. Use capture 0 or capture 1 on an idle GPU.")
    arm = int(sys.argv[2])
    if sys.argv[1]=="capture":
        capture(arm)
    else:
        base,exe = paths(arm)
        assert digest(exe.read_bytes())==BINARY
        with base.with_suffix(".txt").open("xb") as out,base.with_suffix(".err").open("xb") as err:
            subprocess.run([exe,*options(arm)],stdin=subprocess.DEVNULL,stdout=out,stderr=err,check=True)
