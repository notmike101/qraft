"""Full fresh starts using identical graph retirement on four- and six-chunk controls."""
import json
import sys
from opening58 import B, process, read, signatures
from session74 import BINARY
from sweep74 import save, plan
from account74 import SHAPES
import clocks68
import thermal69
import thermal71
import sweep69
import trials62
import trials65
import trials71

RUNS = [
    ("agent74-cache-six74", True, True),
    ("agent74-cache-four74", True, False),
    ("v74-four74", False, False),
    ("v74-six74", False, True),
    ("v74-six74b", False, True),
    ("v74-four74b", False, False),
    ("agent74-cache-four74b", True, False),
    ("agent74-cache-six74b", True, True),
]


def reference(agent):
    return "agent71-cache-fused71" if agent else "v71-fused71"


PAIRS = trials62.Series(74,RUNS,BINARY,trials71.BINARY,reference,("--six-chunks",),save,
                        (*trials71.PAIRS.inherited,"--fused-panel"),plan,reference_version=71,
                        control_schedule=sweep69.plan,common=("--retire-prefill",))


def settings():
    fixed = (B/"v69-fixed.args").read_text().splitlines()
    for name,agent,on in RUNS:
        root,meta = process(name)
        args = meta["args"]
        workers = int(args[args.index("--host-workers")+1])
        assert workers==8 and "--min-free-vram-mib" not in args and "--min-free-ram-mib" not in args
        assert signatures(root,"min_free_vram_mib=")==["min_free_vram_mib=640 min_free_ram_mib=16384"]
        assert signatures(root,"host_workers=")[0].startswith(f"host_workers={workers} host_load=1 ")
        if agent:
            report = json.loads((root/"agent.json").read_bytes())
            assert report["host_workers"]==workers
            assert report["min_free_vram_mib"]==640 and report["min_free_ram_mib"]==16384
        else:
            launch = args[1:]
            del launch[launch.index("--fresh")+1]
            assert launch==fixed+["--four-chunks","--fused-panel","--retire-prefill"]+list(PAIRS.flags if on else ())
        retired, = signatures(root,"retire_prefill ")
        event = dict(part.split("=") for part in retired.split()[1:])
        planned = (plan if on else sweep69.plan)(agent)
        assert signatures(root,"six_windows=")==planned.logs.get("six_windows=",[])
        yield dict(label=name,workers=workers,six_chunks=int(on),vram_mib=640,ram_mib=16384,
                   windows=planned.windows,**event)


def check():
    trials65.check(PAIRS)
    thermal69.check(74,RUNS,"six_chunks",SHAPES)
    thermal71.compare(74,RUNS,"six_chunks")
    rows = read(B/"v74-trials.csv")
    hw = read(B/"v74-hardware.csv")
    for (name,agent,on),record in zip(RUNS,read(B/"v74-settings.csv"),strict=True):
        first = next(r for r in rows if r["label"]==name)
        assert record["label"]==name and int(record["workers"])==8 and int(record["six_chunks"])==on
        assert (int(record["vram_mib"]),int(record["ram_mib"]))==(640,16384)
        assert min(int(r["min_available"]) for r in hw if r["label"]==name)>16384*2**20
        assert int(record["windows"])==(plan if on else sweep69.plan)(agent).windows
        assert int(record["count"])>0 and min(int(record[k]) for k in ("before","after"))>0
        assert 0<float(record["ms"])<float(first["prefill_ms"])
        print(name,"graphs, ms, min MiB",record["count"],record["ms"],
              min(int(r["free"]) for r in rows if r["label"]==name)/2**20)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("attempts",list(trials65.attempts(PAIRS)))
        save("settings",list(settings()))
        trials62.export(PAIRS)
        save("clocks",list(clocks68.samples(74,RUNS)))
        data = read(B/"v74-clocks.csv")
        save("clock-summary",list(clocks68.summarize(data,RUNS,"six_chunks")))
        save("power",list(thermal71.windows(data,RUNS,"six_chunks")))
        save("thermal",list(thermal69.periods(data,RUNS)))
    elif len(sys.argv)==2:
        item = next(run for run in RUNS if run[0]==sys.argv[1])
        print(trials62.validate(*item,PAIRS)[0]["prefill_ms"])
        sys.exit()
    else:
        assert len(sys.argv)==1
    check()
