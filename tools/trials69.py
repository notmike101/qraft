"""Matched independent controls for the four-chunk expert experiment."""
import sys

from session69 import BINARY, save
from sweep69 import plan
import trials62
import trials65
import trials68

RUNS = [
    ("agent69-cache-four69", True, True),
    ("agent68-cache-base69", True, False),
    ("v69-base69", False, False),
    ("v69-four69", False, True),
    ("v69-four69b", False, True),
    ("v69-base69b", False, False),
    ("agent68-cache-base69b", True, False),
    ("agent69-cache-four69b", True, True),
]


def source(agent):
    return "agent68-cache-overlap68" if agent else "v68-overlap68"


PAIRS = trials62.Series(69,RUNS,BINARY,trials68.BINARY,source,("--four-chunks",),save,
                        (*trials68.PAIRS.inherited,"--host-overlap"),plan)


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
            assert launch==fixed+(["--four-chunks"] if on else [])
        if agent:
            report=json.loads((root/"agent.json").read_bytes())
            assert report["host_workers"]==workers and report["host_overlap"] and report["four_chunks"]==on
            assert report["min_free_vram_mib"]==640 and report["min_free_ram_mib"]==16384
        yield dict(label=name,workers=workers,four_chunks=int(on),host_overlap=1,vram_mib=640,ram_mib=16384)


def check():
    from opening58 import read, B
    trials65.check(PAIRS)
    trials=read(B/"v69-trials.csv")
    hardware=read(B/"v69-hardware.csv")
    for (label,agent,on),row in zip(RUNS,read(B/"v69-settings.csv"),strict=True):
        assert row["label"]==label and int(row["host_overlap"])==1 and int(row["four_chunks"])==on and int(row["workers"])==8
        assert (int(row["vram_mib"]),int(row["ram_mib"]))==(640,16384)
        assert min(int(r["free"]) for r in trials if r["label"]==label)>=int(row["vram_mib"])*2**20
        assert min(int(r["min_available"]) for r in hardware if r["label"]==label)>int(row["ram_mib"])*2**20


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("attempts",list(trials65.attempts(PAIRS)))
        save("settings",list(settings()))
        trials62.export(PAIRS)
    elif len(sys.argv)==2:
        item = next(run for run in RUNS if run[0]==sys.argv[1])
        print(trials62.validate(*item,PAIRS)[0]["prefill_ms"])
        sys.exit()
    else:
        assert len(sys.argv)==1
    check()
