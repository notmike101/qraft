"""Matched independent controls for the eight-head attention experiment."""
import sys
from pathlib import Path
import json
from opening58 import B, process, read, signatures

from session67 import BINARY, save
import trials62
import trials65
import trials66

RUNS = [
    ("agent66-cache-base67", True, False),
    ("agent67-cache-heads67", True, True),
    ("v67-heads67", False, True),
    ("v67-base67", False, False),
    ("v67-retrybase67b", False, False),
    ("v67-heads67b", False, True),
    ("agent67-cache-heads67b", True, True),
    ("agent66-cache-base67b", True, False),
]


def source(agent):
    return "agent66-cache-group66" if agent else "v66-group66"


PAIRS = trials62.Series(67,RUNS,BINARY,trials66.BINARY,source,("--eight-heads",),save,
                        (*trials66.PAIRS.inherited,"--group-delta"))


EXCLUDED = [("v67-base67b","v67-retrybase67b",5,"verification graph headroom")]


def failures():
    for label,repeat,count,reason in EXCLUDED:
        root = Path("results",label)
        meta = json.loads((root/"identity.json").read_bytes())
        other,again = process(repeat)
        assert meta["code"]==1 and meta["sha256"]==again["sha256"]==BINARY
        assert meta["args"][1:]==again["args"][1:] and "--profile" not in meta["args"]
        assert signatures(root,"error ")==["error "+reason]
        assert signatures(root,"cached=")==["cached=0 evaluated=150000"]+["cached=150000 evaluated=0"]*count
        assert len(signatures(root,"checkpoint=restore pos=150000 "))==count
        for key in ("generated_ids ","kv_misses=","bank_steps="):
            assert signatures(root,key)==signatures(other,key)[:count]
        runs = [dict(x.split("=") for x in r.split()) for r in signatures(root,"run=")]
        assert len(runs)==count
        for i,r in enumerate(runs):
            assert int(r["free"])>=640*2**20 and int(r["seed"])==16+i and int(r["eos"])==1
        gpu = read(root/"gpu.csv")
        ms, = signatures(root,"prefill_ms=")
        yield dict(label=label,repeat=repeat,pid=meta["pid"],binary_sha256=BINARY,
                   exit_code=meta["code"],reason=reason,completed_replies=count,
                   last_success_free_mib=int(runs[-1]["free"])//2**20,failed_free_below_mib=640,
                   peak_device_mib=max(int(list(r.values())[1]) for r in gpu),
                   prefill_ms=ms.split("=")[1],wall_s=round(meta["wall"],6))


def check():
    failed = read(B/"v67-exclusions.csv")
    trials65.check(PAIRS,failed)
    for r,(label,repeat,n,reason) in zip(failed,EXCLUDED,strict=True):
        assert (r["label"],r["repeat"],int(r["completed_replies"]),r["reason"])==(label,repeat,n,reason)
        assert r["exit_code"]=="1" and r["binary_sha256"]==BINARY and float(r["prefill_ms"])>0
        assert int(r["last_success_free_mib"])>=640 and int(r["failed_free_below_mib"])==640
        print("incomplete",label,reason,"repeat",repeat)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        excluded=list(failures())
        save("exclusions",excluded)
        save("attempts",list(trials65.attempts(PAIRS,excluded)))
        trials62.export(PAIRS)
    elif len(sys.argv)==2:
        item = next(run for run in RUNS if run[0]==sys.argv[1])
        print(trials62.validate(*item,PAIRS)[0]["prefill_ms"])
        sys.exit()
    else:
        assert len(sys.argv)==1
    check()
