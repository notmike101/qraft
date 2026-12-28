"""Matched empty-state trials of compact down schedules during prefill."""
from statistics import mean
import sys

from opening58 import B, read
import session76
import trials76
from session82 import BINARY, save, SHAPES
from sweep76 import plan
from trials62 import Series
import trials74

RUNS = [
    ("agent82-cache-compact82", True, True),
    ("agent76-cache-keep82", True, False),
    ("v82-keep82", False, False),
    ("v82-compact82", False, True),
    ("v82-compact82b", False, True),
    ("v82-keep82b", False, False),
    ("agent76-cache-keep82b", True, False),
    ("agent82-cache-compact82b", True, True),
]


def reference(agent):
    return "agent76-cache-drain76" if agent else "v76-drain76"


previous = trials76.PAIRS
PAIRS = Series(82,RUNS,BINARY,session76.BINARY,reference,("--compact-down",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=76,
               control_schedule=plan)


def paired_report():
    data = read(B/"v82-trials.csv")
    for agent in (False,True):
        case = "agent" if agent else "fixed"
        runs = [(label,on) for label,a,on in RUNS if a==agent]
        assert len(runs)==4 and [on for _,on in runs[:2]]==[agent,not agent]
        assert [on for _,on in runs[2:]]==[not agent,agent]
        results = {}
        for on in (False,True):
            rows = [r for r in data if r["case"]==case and int(r["compact_down"])==on]
            fresh = [r for r in rows if not int(r["cached"])]
            assert len(fresh)==2 and len(rows)==(8 if agent else 12)
            assert [r["label"] for r in fresh]==[name for name,enabled in runs if enabled==on]
            for r in fresh:
                results[r["label"]] = (float(r["prefill_ms"])/1000,float(r["ttft_ms"])/1000,float(r["process_s"]))
            intervals = sum(int(r["visible"])-1 for r in rows)
            seconds = sum(float(r["last_ms"])-float(r["ttft_ms"]) for r in rows)/1000
            print(case,"compact",int(on),"mean prefill/TTFT/process s",
                  *(round(mean(vals),4) for vals in zip(*(results[r["label"]] for r in fresh),strict=True)),
                  "pooled/min tok/s",round(intervals/seconds,4),min(float(r["visible_tps"]) for r in rows))
            if agent:
                follow = [r for r in rows if int(r["cached"])]
                assert intervals==2*4511 and sum(int(r["visible"]) for r in follow)==2*2979
                print("follow-up tok/s including waits",round(2*2979*1000/sum(float(r["last_ms"]) for r in follow),4))
        for i in (0,2):
            control,test = sorted(runs[i:i+2],key=lambda r:r[1])
            savings = [a-b for a,b in zip(results[control[0]],results[test[0]],strict=True)]
            assert min(savings)>0
            print(test[0],"paired prefill/TTFT/process savings s",*(round(x,4) for x in savings))


if __name__=="__main__":
    trials74.main(PAIRS,SHAPES)
    if len(sys.argv)==1 or sys.argv[1:]==["export"]:
        paired_report()
