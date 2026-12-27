"""Independent fixed-context checks for retiring prefill graphs before decoding."""
import csv
import sys

from opening58 import B, process, read, signatures
from sweep69 import plan
from trials60 import STABLE
import clocks68
import trials59
import trials62
import trials65
import trials71

BINARY = "4d86e34f891e55f23922245646c4e4e58753306bad28f337f53437c4735f1567"
RUNS = [
    ("v72-retire72",False,True),
    ("v72-keep72",False,False),
    ("v72-keep72b",False,False),
    ("v72-retire72b",False,True),
]


def save(name,rows):
    with (B/f"v72-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def reference(agent):
    assert not agent
    return "v71-fused71"


PAIRS = trials62.Series(72,RUNS,BINARY,trials71.BINARY,reference,("--retire-prefill",),save,
                        (*trials71.PAIRS.inherited,"--fused-panel"),plan,control_schedule=plan)


def validate(name,agent,on):
    rows = trials62.validate(name,agent,on,PAIRS)
    root,meta = process(name)
    assert signatures(root,"min_free_vram_mib=")==["min_free_vram_mib=640 min_free_ram_mib=16384"]
    retired = signatures(root,"retire_prefill ")
    assert len(retired)==int(on)
    event = dict(x.split("=") for x in retired[0].split()[1:]) if on else {}
    _,diagnostic = signatures(root,"diagnostic=")[0].split(" free=",1)
    for i,r in enumerate(rows):
        r["initial_free"] = int(diagnostic.split()[0]) if not i else ""
        for key in ("count","before","after","ms"):
            r["retire_"+key] = event.get(key,"") if not i else ""
    return rows


def check():
    rows = read(B/"v72-trials.csv")
    attempts = read(B/"v72-attempts.csv")
    ref = [r for r in read(B/"v71-trials.csv") if r["label"]==reference(False)]
    assert len(rows)==len(RUNS)*6 and len(ref)==6
    clocks68.check(72,RUNS,"retire_prefill")
    rounds = read(B/"v72-rounds.csv")
    controls = [r for r in read(B/"v71-rounds.csv") if r["label"]==reference(False)]
    chunks = read(B/"v72-chunks.csv")
    end = -1.
    for (name,_,on),start in zip(RUNS,attempts,strict=True):
        assert name==start["label"] and int(start["exit_code"])==0 and float(start["start_s"])>end
        end = float(start["start_s"])+float(start["wall_s"])
        sample = [r for r in rows if r["label"]==name]
        costs = [r for r in rounds if r["label"]==name]
        assert [int(r["pos"]) for r in chunks if r["label"]==name]==plan(False).ends
        for r,c in zip(costs,controls,strict=True):
            assert all(r[k]==c[k] for k in ("run","width","rounds"))
        first = sample[0]
        assert start["pid"]==str(first["pid"]) and abs(float(first["process_s"])-float(start["wall_s"]))<.00001
        for i,(r,old) in enumerate(zip(sample,ref,strict=True)):
            assert all(r[k]==old[k] for k in (*STABLE,"skips","fallbacks"))
            assert int(r["free"])>=640*2**20 and int(r["seed"])==16+i
            assert int(r["retire_prefill"])==on and r["binary_sha256"]==BINARY
            assert all(int(r[f[2:].replace("-","_")])==1 for f in PAIRS.inherited)
            if on and not i:
                assert int(r["retire_count"])>0 and 0<float(r["retire_ms"])<float(r["prefill_ms"])
                assert min(int(r["retire_before"]),int(r["retire_after"]))>0
            else:
                assert all(not r["retire_"+k] for k in ("before","after","ms","count"))
        freed = (int(first["retire_after"])-int(first["retire_before"]))/2**20 if on else 0.
        speed = 1000*sum(int(r["visible"])-1 for r in sample)/sum(
            float(r["last_ms"])-float(r["ttft_ms"]) for r in sample)
        print(name,"release MiB, ms, lowest MiB, prefill s, wall s, pooled t/s",round(freed,3),
              first["retire_ms"] or "-",min(int(r["free"]) for r in sample)/2**20,
              round(float(first["prefill_ms"])/1000,3),round(float(first["process_s"]),3),round(speed,3))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        options = {label:on for label,_,on in RUNS}
        def collect(label,agent,wide):
            assert wide
            return validate(label,agent,options[label])
        def publish(name,rows):
            if name!="waits":
                save(name,rows)
            else:
                assert not rows
        trials59.export([(label,agent,True) for label,agent,_ in RUNS],collect,publish)
        save("clocks",list(clocks68.samples(72,RUNS)))
        save("clock-summary",list(clocks68.summarize(read(B/"v72-clocks.csv"),RUNS,"retire_prefill")))
        save("attempts",list(trials65.attempts(PAIRS)))
    elif len(sys.argv)==2:
        rows = validate(*next(r for r in RUNS if r[0]==sys.argv[1]))
        print(rows[0]["prefill_ms"],rows[0]["retire_before"],rows[0]["retire_after"],rows[0]["retire_ms"])
        sys.exit()
    else:
        assert len(sys.argv)==1
    check()
