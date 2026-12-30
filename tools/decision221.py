"""Recompute qualification from public turn data and reconcile extra counters with local logs."""
from statistics import mean,stdev
import re
import sys

from opening58 import B,read,process,signatures
from qualify import VERSION,RUNS,ORDER,FIRST,PAIRS,metrics,check
from tiles94 import save
from thermal71 import windows


def table(kind):
    return read(B/f"v{VERSION}-{kind}.csv")


def extract(runs):
    for label,case,arm in runs:
        root,_ = process(label)
        def values(key):
            return [dict(re.findall(r"(\w+)=([\d.]+)",line)) for line in signatures(root,key)]
        diag, = values("diagnostic=fresh")
        assert int(diag["vocab"])==26624 and int(diag["target_vocab"])==248320
        pool, = values("expert_cache ")
        move, = values("relocate ")
        sweep, = values("sweep_space=")
        phases = signatures(root,"per_round_ms ")
        stops = values("agent_done=")
        skip = values("tail_skips ")
        runs_log = values("run=")
        if case=="fixed":
            assert not stops
        else:
            info, = values("agent_tokens=")
            assert int(info["agent_tokens"])+int(info["reserve"])<=int(info["cap"])<=262144
            assert len(stops)==len(runs_log)
        assert len(skip)==(0 if arm==57 else len(runs_log))
        for i,(phase,r,expert,kv) in enumerate(zip(phases,runs_log,values("bank_steps="),values("kv_misses="),strict=True)):
            costs = dict(zip(("draft_ms","verify_ms","sample_ms","rollback_ms","publish_ms"),
                             (round(float(t)*int(r["rounds"]),6) for t in phase.split()[1:]),strict=True))
            yield dict(label=label,turn=i,case=case,arm=arm,**costs,skips=skip[i]["count"] if skip else 0,
                       frontier=stops[i]["frontier"] if stops else "",fallbacks=r["fallbacks"],
                       expert_misses=expert["misses"],kv_misses=kv["kv_misses"],
                       capacity=pool["capacity"],protected=pool["keep"],sweep_bytes=sweep["sweep_bytes"],
                       relocate_host=move["host"],relocate_device=move["d2d"])


def statistics(rows,power):
    starts = [r for r in rows if not int(r["turn"])]
    count = len(starts)
    assert count==(1 if VERSION==223 and rows[0]["case"] in ("ledger","rollout","hot") else 2)
    result = metrics(rows)
    def average(field):
        values = [float(t[field]) for t in starts if t[field]!=""]
        return mean(values) if len(values)==count else ""
    def total(field):
        return sum(int(r[field]) for r in rows)
    energy = [power[s["label"]] for s in starts]
    result.update(initial=int(starts[0]["evaluated"]),load_ms=average("load_ms"),tokenize_ms=average("tokenize_ms"),
                  free_mib=min(int(r["free"]) for r in rows)/2**20,rounds=total("rounds")//count,
                  acceptance=total("accepted")/total("proposals") if total("proposals") else "",
                  requested_expert=total("expert_bytes")//count,requested_kv=total("kv_bytes")//count,
                  mean_kj=mean(float(r["board_kj"]) for r in energy),mean_mhz=mean(float(r["mean_mhz"]) for r in energy))
    for field in ("prefill","wall","pooled","follow"):
        run_metrics = [metrics([r for r in rows if r["label"]==s["label"]])[field] for s in starts]
        result[field+"_sd"] = stdev(run_metrics) if count>1 else ""
    return result


def gates(results):
    for case,field,limit,maximum in (("fixed","prefill",118,True),("cache","prefill",155,True),
                                     ("fixed","pooled",316,False),("fixed","slowest",300,False),
                                     ("cache","pooled",190,False),("cache","follow",148,False)):
        actual = results[case,PAIRS.version][field]
        control = results[case,147][field]
        ok = actual<=limit if maximum else actual>=limit
        if field in ("pooled","follow"):
            ok &= actual>=0.98*control
        yield case,field,actual,limit,ok


def report(runs):
    data = table("trials")
    extra = table("work")
    power = {r["label"]:r for r in table("power")}
    resources = table("resources")
    assert [r["label"] for r in resources]==[n for n,_,_ in runs]
    for t,w in zip(data,extra,strict=True):
        assert all(t[k]==w[k] for k in ("label","turn","case","arm"))
        assert int(w["kv_misses"])*8192==int(t["kv_bytes"])
        assert int(w["protected"])==(96 if w["arm"]=="57" else 0)
        if w["frontier"]:
            assert int(t["occupied"])-int(w["frontier"]) in (0,1)
        if t["case"] in FIRST and int(t["turn"])==0:
            assert int(t["evaluated"])==FIRST[t["case"]]
    for r in resources:
        assert int(r["free_ram"])>=16384*2**20 and int(r["max_dedicated"])>0
    attempts = table("attempts")
    assert all(float(b["start_s"])>=float(a["start_s"])+float(a["wall_s"]) for a,b in zip(attempts,attempts[1:]))
    layout = [(n,c!="fixed",a) for n,c,a in runs]
    for row in windows(table("clocks"),layout,"arm"):
        assert all(power[row["label"]][k]==str(v) for k,v in row.items() if k!="case")
    results = {}
    for case,arms in ORDER.items():
        if not any(c==case for _,c,_ in runs):
            continue
        for arm in arms:
            rows = [r for r in data if r["case"]==case and int(r["arm"])==arm]
            result = statistics(rows,power)
            results[case,arm]=result
            print(case,arm,*(f"{k} {result[k]:.4f}" for k in ("prefill","wall","pooled","follow","slowest","free_mib")))
    for case,k,v,limit,passed in gates(results):
        print(case,k,f"{v:.6f}",limit,"PASS" if passed else "FAIL")
    return [dict(case=c,arm=a,**metrics_) for (c,a),metrics_ in results.items()]


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Optional export reads local logs.")
    check(RUNS)
    if sys.argv[1:]:
        save(VERSION,"work",list(extract(RUNS)))
    rows = report(RUNS)
    if sys.argv[1:]:
        save(VERSION,"summary",rows)
    assert [{k:str(v) for k,v in r.items()} for r in rows]==table("summary")
