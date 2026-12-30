"""Compare matched fresh requests and streaming metrics without combining their time intervals."""
from statistics import mean
import sys

from opening58 import B, read


def stream(rows):
    intervals = sum(int(r["visible"])-1 for r in rows)
    seconds = sum(float(r["last_ms"])-float(r["ttft_ms"]) for r in rows)/1000
    return intervals/seconds


def follow(rows):
    return 1000*sum(int(r["visible"]) for r in rows)/sum(float(r["last_ms"]) for r in rows)


def starts(series, root=B):
    rows = read(root/f"v{series.version}-trials.csv")
    flags = [name[2:].replace("-","_") for name in series.flags]
    assert flags
    for label,agent,on in series.runs:
        turns = [r for r in rows if r["label"]==label]
        assert [int(t["seed"]) for t in turns]==list(range(16,20 if agent else 22))
        assert all(t["binary_sha256"]==series.binary for t in turns)
        assert all(int(t[flag])==on for t in turns for flag in flags)
        assert all(t["case"]==("agent" if agent else "fixed") for t in turns)
        first = turns[0]
        assert int(first["evaluated"])==(192574 if agent else 150000) and not int(first["cached"])
        assert all(int(r["cached"])>0 and int(r["free"])>=640*2**20 for r in turns[1:])
        assert int(first["free"])>=640*2**20
        for r in turns:
            assert abs(stream([r])-float(r["visible_tps"]))<0.00001
        yield label,agent,on,turns


def summarize(series):
    runs = list(starts(series))
    assert len(runs)==8
    for agent in (False,True):
        case = "review" if agent else "fixed"
        group = [r for r in runs if r[1]==agent]
        assert [on for _,_,on,_ in group]==[agent,not agent,not agent,agent]
        results = {}
        for on in (False,True):
            chosen = [turns for _,_,active,turns in group if active==on]
            fresh = [r[0] for r in chosen]
            warm = [r for turns in chosen for r in turns[1:]]
            rows = [r for turns in chosen for r in turns]
            pooled = stream(rows)
            worst = min(stream([r]) for r in rows)
            report = dict(prefill_s=mean(float(r["prefill_ms"]) for r in fresh)/1000,
                          cold_ttft_s=mean(float(r["ttft_ms"]) for r in fresh)/1000,
                          full_s=mean(float(r["process_s"]) for r in fresh),
                          load_s=mean(float(r["load_ms"]) for r in fresh)/1000,
                          tokenize_ms=mean(float(r["tokenize_ms"]) for r in fresh),
                          warm_ttft_ms=mean(float(r["ttft_ms"]) for r in warm),
                          worst_warm_ms=max(float(r["ttft_ms"]) for r in warm),
                          stream_tps=pooled,worst_tps=worst,
                          min_free_mib=min(int(r["free"]) for r in rows)/2**20,
                          accepted_pct=100*sum(int(r["accepted"]) for r in rows)/sum(int(r["proposals"]) for r in rows),
                          intervals_per_round=sum(int(r["visible"])-1 for r in rows)/sum(int(r["rounds"]) for r in rows))
            if agent:
                assert sum(int(r["visible"]) for r in warm)==5958
                report.update(follow_tps=follow(warm))
            else:
                report.update(replies_300=sum(stream([r])>=300 for r in rows))
            passed = report["prefill_s"]<=(135 if agent else 100) and (
                pooled>=300 and report["follow_tps"]>=200 if agent else pooled>=316 and worst>=300)
            print(case,"candidate" if on else "control",{k:round(x,4) for k,x in report.items()},
                  "speed thresholds",passed)
            results[on] = report

        for offset in (0,2):
            pair = group[offset:offset+2]
            (_,_,_,control),(label,_,_,candidate) = sorted(pair,key=lambda run:run[2])
            for a,b in zip(control,candidate,strict=True):
                assert all(a[k]==b[k] for k in ("seed","evaluated","cached","output_ids_sha256","eos","visible",
                                                  "rounds","proposals","accepted","rollbacks","expert_bytes","kv_bytes"))
            diff = {key:(float(control[0][key])-float(candidate[0][key]))/div
                    for key,div in (("prefill_ms",1000),("ttft_ms",1000),("process_s",1))}
            print(label,"saved s",*(round(x,5) for x in diff.values()),
                  "stream delta",round(stream(candidate)-stream(control),4))
        print(case,"mean savings s",*(round(results[False][k]-results[True][k],5)
                                      for k in ("prefill_s","cold_ttft_s","full_s")))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["99"],["103"],["105"],["108"],["112"],["114"],["117"],["121"],["131"],["133"],["137"],["142"],["143"],["147"],["148"],["149"],["154"],["161"],["162"],["169"],["179"],["192"],["209"],["218"],["219"],["220"]):
        raise SystemExit("Enable assertions and optionally select 99, 103, 105, 108, 112, 114, 117, 121, 131, 133, 137, 142, 143, 147, 148, 149, 154, 161, 162, 169, 179, 192, 209, 218, 219 or 220")
    if sys.argv[1:]==["220"]:
        from trials220 import PAIRS
    elif sys.argv[1:]==["219"]:
        from trials219 import PAIRS
    elif sys.argv[1:]==["218"]:
        from trials218 import PAIRS
    elif sys.argv[1:]==["209"]:
        from trials209 import PAIRS
    elif sys.argv[1:]==["192"]:
        from trials192 import PAIRS
    elif sys.argv[1:]==["179"]:
        from trials179 import PAIRS
    elif sys.argv[1:]==["169"]:
        from trials169 import PAIRS
    elif sys.argv[1:]==["162"]:
        from trials162 import PAIRS
    elif sys.argv[1:]==["161"]:
        from trials161 import PAIRS
    elif sys.argv[1:]==["154"]:
        from trials154 import PAIRS
    elif sys.argv[1:]==["149"]:
        from trials149 import PAIRS
    elif sys.argv[1:]==["148"]:
        from trials148 import PAIRS
    elif sys.argv[1:]==["147"]:
        from trials147 import PAIRS
    elif sys.argv[1:]==["143"]:
        from trials143 import PAIRS
    elif sys.argv[1:]==["142"]:
        from trials142 import PAIRS
    elif sys.argv[1:]==["137"]:
        from trials137 import PAIRS
    elif sys.argv[1:]==["133"]:
        from trials133 import PAIRS
    elif sys.argv[1:]==["131"]:
        from trials131 import PAIRS
    elif sys.argv[1:]==["121"]:
        from trials121 import PAIRS
    elif sys.argv[1:]==["117"]:
        from trials117 import PAIRS
    elif sys.argv[1:]==["114"]:
        from trials114 import PAIRS
    elif sys.argv[1:]==["112"]:
        from trials112 import PAIRS
    elif sys.argv[1:]==["108"]:
        from trials108 import PAIRS
    elif sys.argv[1:]==["105"]:
        from trials105 import PAIRS
    elif sys.argv[1:]==["103"]:
        from trials103 import PAIRS
    else:
        from trials99 import PAIRS
    summarize(PAIRS)
