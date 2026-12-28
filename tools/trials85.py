"""Matched empty-state trials of 32-route fused gate products during prefill."""
from statistics import mean
import sys

from opening58 import B, read, signatures, process
import session82
import trials82
from session85 import BINARY, save, SHAPES
from sweep76 import plan
from trials62 import Series
import trials74

RUNS = [
    ("agent85-cache-quad85", True, True),
    ("agent82-cache-keep85", True, False),
    ("v85-keep85", False, False),
    ("v85-quad85", False, True),
    ("v85-quad85b", False, True),
    ("v85-keep85b", False, False),
    ("agent82-cache-keep85b", True, False),
    ("agent85-cache-quad85b", True, True),
]


def reference(agent):
    return "agent82-cache-compact82" if agent else "v82-compact82"


previous = trials82.PAIRS
PAIRS = Series(85,RUNS,BINARY,session82.BINARY,reference,("--quad-gate",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=82,
               control_schedule=plan,common=("--lean-reserve",))


def anchors(runs=RUNS):
    for name,agent,on in runs:
        root,_ = process(name)
        anchor, = signatures(root,"anchor=")
        layout = dict(field.split("=") for field in anchor.split())
        copies = signatures(root,"checkpoint=")
        if not copies:
            yield dict(label=name,**layout,checkpoint="none",pos=0,ms=0,pcie=0,bytes=0)
        for line in copies:
            yield dict(label=name,**layout,**dict(field.split("=") for field in line.split()))


def check_anchors(series=PAIRS):
    data = read(B/f"v{series.version}-anchors.csv")
    assert list(dict.fromkeys(r["label"] for r in data))==[label for label,_,_ in series.runs]
    for label,agent,on in series.runs:
        rows = [r for r in data if r["label"]==label]
        assert [r["checkpoint"] for r in rows]==(["none"] if agent else ["save"]+["restore"]*5)
        for r in rows:
            assert r["anchor"]==("unused" if agent else "host")
            assert int(r["budget"])==68278272
            assert int(r["draft_used"])==(963823360 if agent else 727893760)
            assert int(r["draft_capacity"])-int(r["draft_used"])==5683456
            assert int(r["bytes"])==int(r["pcie"])==(0 if agent else 67174400)
            assert int(r["pos"])==(0 if agent else 150000)
            assert (float(r["ms"])==0 if agent else float(r["ms"])>0)


def paired_report(series=PAIRS):
    data = read(B/f"v{series.version}-trials.csv")
    flag = series.flags[0][2:].replace("-","_")
    for agent in (False,True):
        case = "agent" if agent else "fixed"
        runs = [(label,on) for label,a,on in series.runs if a==agent]
        assert len(runs)==4 and [on for _,on in runs[:2]]==[agent,not agent]
        assert [on for _,on in runs[2:]]==[not agent,agent]
        results = {}
        for on in (False,True):
            rows = [r for r in data if r["case"]==case and int(r[flag])==on]
            fresh = [r for r in rows if not int(r["cached"])]
            assert len(fresh)==2 and len(rows)==(8 if agent else 12)
            assert [r["label"] for r in fresh]==[name for name,enabled in runs if enabled==on]
            for r in fresh:
                results[r["label"]] = (float(r["prefill_ms"])/1000,float(r["ttft_ms"])/1000,float(r["process_s"]))
            intervals = sum(int(r["visible"])-1 for r in rows)
            seconds = sum(float(r["last_ms"])-float(r["ttft_ms"]) for r in rows)/1000
            print(case,flag,int(on),"mean prefill/TTFT/process s",
                  *(round(mean(vals),4) for vals in zip(*(results[r["label"]] for r in fresh),strict=True)),
                  "pooled/min tok/s",round(intervals/seconds,4),min(float(r["visible_tps"]) for r in rows))
            if agent:
                follow = [r for r in rows if int(r["cached"])]
                assert intervals==2*4511 and sum(int(r["visible"]) for r in follow)==2*2979
                print("follow-up tok/s including waits",round(2*2979*1000/sum(float(r["last_ms"]) for r in follow),4))
        for i in (0,2):
            control,test = sorted(runs[i:i+2],key=lambda r:r[1])
            savings = [a-b for a,b in zip(results[control[0]],results[test[0]],strict=True)]
            print(test[0],"paired prefill/TTFT/process savings s",*(round(x,4) for x in savings))


def run(series,shapes):
    if __debug__ and sys.argv[1:]==["export"]:
        series.writer("anchors",list(anchors(series.runs)))
    trials74.main(series,shapes)
    if len(sys.argv)==1 or sys.argv[1:]==["export"]:
        check_anchors(series)
        paired_report(series)


if __name__=="__main__":
    run(PAIRS,SHAPES)
