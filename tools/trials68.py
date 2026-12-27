"""Matched independent controls for the overlapped host staging experiment."""
import sys

from session68 import BINARY, save
import trials62
import trials65
import trials67

RUNS = [
    ("v68-base68", False, False),
    ("v68-overlap68", False, True),
    ("agent68-cache-overlap68", True, True),
    ("agent66-cache-base68", True, False),
    ("agent66-cache-base68b", True, False),
    ("agent68-cache-overlap68b", True, True),
    ("v68-overlap68b", False, True),
    ("v68-base68b", False, False),
]


def source(agent):
    return "agent66-cache-base67" if agent else "v67-base67"


PAIRS = trials62.Series(68,RUNS,BINARY,trials67.BINARY,source,("--host-overlap",),save,
                        trials67.PAIRS.inherited)


def settings():
    from opening58 import process, signatures
    import json
    for name,agent,on in RUNS:
        root,meta = process(name)
        args = meta["args"]
        workers = int(args[args.index("--host-workers")+1])
        assert workers==8 and "--min-free-vram-mib" not in args and "--min-free-ram-mib" not in args
        assert signatures(root,"min_free_vram_mib=")==["min_free_vram_mib=640 min_free_ram_mib=16384"]
        assert signatures(root,"host_workers=")[0].startswith(f"host_workers={workers} host_load=1 ")
        if agent:
            report=json.loads((root/"agent.json").read_bytes())
            assert report["host_workers"]==workers and report["host_overlap"]==on
            assert report["min_free_vram_mib"]==640 and report["min_free_ram_mib"]==16384
        yield dict(label=name,workers=workers,host_overlap=int(on),vram_mib=640,ram_mib=16384)


def check():
    from opening58 import read, B
    trials65.check(PAIRS)
    trials=read(B/"v68-trials.csv")
    hardware=read(B/"v68-hardware.csv")
    for (label,agent,on),row in zip(RUNS,read(B/"v68-settings.csv"),strict=True):
        assert row["label"]==label and int(row["host_overlap"])==on and int(row["workers"])==8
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
