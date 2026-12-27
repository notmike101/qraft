"""Matched independent controls for the fused expert activation experiment."""
import sys

from session71 import BINARY, save
from sweep69 import plan
import trials62
import trials65
import trials69

RUNS = [
    ("agent71-cache-fused71", True, True),
    ("agent69-cache-base71", True, False),
    ("v71-base71r", False, False),
    ("v71-fused71", False, True),
    ("v71-fused71b", False, True),
    ("v71-base71b", False, False),
    ("agent69-cache-base71b", True, False),
    ("agent71-cache-fused71b", True, True),
]


def source(agent):
    return "agent69-cache-four69" if agent else "v69-four69"


PAIRS = trials62.Series(71,RUNS,BINARY,trials69.BINARY,source,("--fused-panel",),save,
                        (*trials69.PAIRS.inherited,"--four-chunks"),plan,
                        reference_version=69,control_schedule=plan)


EXCLUDED = [("v71-base71","v71-base71r")]


def exclusions():
    from opening58 import process, signatures
    from pathlib import Path
    import json
    for label,retry in EXCLUDED:
        root = Path("results",label)
        meta = json.loads((root/"identity.json").read_bytes())
        old,repeated = process(retry)
        assert meta["code"]==1 and meta["sha256"]==repeated["sha256"]==BINARY
        assert meta["args"][1:]==repeated["args"][1:]
        error, = signatures(root,"error ")
        assert error in ("error verification graph headroom","error end headroom")
        info, = signatures(root,"headroom_free_bytes=")
        free,needed = [int(k.split("=")[1]) for k in info.split()]
        assert 0<free<needed==640*2**20
        completed = signatures(root,"run=")
        n = len(completed)
        assert signatures(root,"generated_ids ")==signatures(old,"generated_ids ")[:n]
        ms, = signatures(root,"prefill_ms=")
        yield dict(label=label,repeat=retry,pid=meta["pid"],binary_sha256=BINARY,
                   exit_code=meta["code"],reason=error,completed_replies=n,
                   last_success_free=int(completed[-1].split("free=")[1]) if n else "",
                   failed_free=free,required=needed,prefill_ms=ms.split("=")[1],wall_s=round(meta["wall"],6))


def settings():
    from opening58 import B, process, signatures
    import json
    fixed = (B/"v69-fixed.args").read_text().splitlines()
    for name,agent,on in RUNS:
        root,meta = process(name)
        args = meta["args"]
        workers = int(args[args.index("--host-workers")+1])
        assert workers==8 and "--min-free-vram-mib" not in args and "--min-free-ram-mib" not in args
        assert signatures(root,"min_free_vram_mib=")==["min_free_vram_mib=640 min_free_ram_mib=16384"]
        assert signatures(root,"host_workers=")[0].startswith(f"host_workers={workers} host_load=1 ")
        if not agent:
            launch = args[1:]
            del launch[launch.index("--fresh")+1]
            assert launch==fixed+["--four-chunks"]+(["--fused-panel"] if on else [])
        if agent:
            report=json.loads((root/"agent.json").read_bytes())
            assert report["host_workers"]==workers and report["host_overlap"] and report["four_chunks"] and report["fused_panel"]==on
            assert report["min_free_vram_mib"]==640 and report["min_free_ram_mib"]==16384
        yield dict(label=name,workers=workers,four_chunks=1,fused_panel=int(on),host_overlap=1,vram_mib=640,ram_mib=16384)


def check():
    from opening58 import read, B
    excluded = read(B/"v71-exclusions.csv")
    assert [(r["label"],r["repeat"]) for r in excluded]==EXCLUDED
    for r in excluded:
        assert r["binary_sha256"]==BINARY and int(r["exit_code"])==1
        assert int(r["required"])==640*2**20>int(r["failed_free"])>0
        assert 0<=int(r["completed_replies"])<6 and 0<float(r["prefill_ms"])<1000*float(r["wall_s"])
    trials65.check(PAIRS,excluded)
    trials=read(B/"v71-trials.csv")
    hardware=read(B/"v71-hardware.csv")
    for (label,agent,on),row in zip(RUNS,read(B/"v71-settings.csv"),strict=True):
        assert row["label"]==label and int(row["host_overlap"])==1 and int(row["four_chunks"])==1 and int(row["fused_panel"])==on and int(row["workers"])==8
        assert (int(row["vram_mib"]),int(row["ram_mib"]))==(640,16384)
        assert min(int(r["free"]) for r in trials if r["label"]==label)>=int(row["vram_mib"])*2**20
        assert min(int(r["min_available"]) for r in hardware if r["label"]==label)>int(row["ram_mib"])*2**20


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        failed = list(exclusions())
        save("exclusions",failed)
        save("attempts",list(trials65.attempts(PAIRS,failed)))
        save("settings",list(settings()))
        trials62.export(PAIRS)
    elif len(sys.argv)==2:
        item = next(run for run in RUNS if run[0]==sys.argv[1])
        print(trials62.validate(*item,PAIRS)[0]["prefill_ms"])
        sys.exit()
    else:
        assert len(sys.argv)==1
    check()
