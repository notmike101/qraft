"""Compare loop-entry loads or warp-shared decoding with unchanged Q8 projections."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median
import sys

from basalt70 import instructions
from issue90 import FIELDS, SAMPLES_ORDER
from opening58 import B, digest, read
from sites202 import verify
from tiles94 import save

ORDER = ((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))
DIRECTIONS = ("forward","reverse")


def timings():
    for d in DIRECTIONS:
        with Path(f"results/v{V}-{d}.log").open() as f:
            assert f.readline().strip()=="exact cases=9 arms=4 words=17301504 per arm plus fences"
            yield from csv.DictReader(f)


def summarize(rows):
    rows = iter(rows)
    for d in DIRECTIONS:
        obs = defaultdict(list)
        for p in range(24):
            for j in range(9):
                phase,key,pos,l,n,m = SAMPLES_ORDER[j if d=="forward" else 8-j]
                order = ORDER[(p+j)%4]
                for slot in range(4):
                    r = next(rows)
                    arm = order[slot if d=="forward" else 3-slot]
                    assert r["direction"]==d and [int(r[k]) for k in
                        ("pass","slot","position","layer","n","m","arm","reps")]==[p,slot,pos,l,n,m,arm,12]
                    us = float(r["ms"])*1000/12
                    assert 0<us<10000
                    obs[key,phase,arm].append((slot,us))
        for phase,key,pos,l,n,m in SAMPLES_ORDER:
            ctrl = obs[key,phase,0]
            for arm in (1,2,3):
                alt = obs[key,phase,arm]
                for side in ("all","control_first","candidate_first"):
                    pairs = [(x,y) for (i,x),(j,y) in zip(ctrl,alt,strict=True)
                             if side=="all" or (i<j)==(side=="control_first")]
                    assert len(pairs)==(24 if side=="all" else 12)
                    a,b = (median(v) for v in zip(*pairs))
                    yield dict(direction=d,phase=phase,projection=key,arm=arm,order=side,pairs=len(pairs),
                               baseline_us=round(a,5),test_us=round(b,5),change_pct=round((b/a-1)*100,6))
    assert next(rows,None) is None

def weighted(rows,arms=(1,2,3),directions=DIRECTIONS,traces=(147,192)):
    for trace in traces:
        weights = {}
        for r in read(B/f"v{trace}-products.csv"):
            for phase,key,_,_,n,m in SAMPLES_ORDER:
                start = dict(early=0,middle=79872,late=153088)[phase]
                if [int(r[k]) for k in ("start_token","inputs","outputs")] == [start,n,m]:
                    assert int(r["rows"]) == 256*int(r["calls"]) and (phase,key) not in weights
                    weights[phase,key] = int(r["elapsed_ns"])/1e9
        assert len(weights)==9
        for d in directions:
            for arm in arms:
                for side in ("all","control_first","candidate_first"):
                    group = [r for r in rows if (r["direction"],r["arm"],r["order"])==(d,arm,side)]
                    assert len(group)==9
                    delta = sum(weights[r["phase"],r["projection"]]*r["change_pct"]/100 for r in group)
                    yield dict(trace=trace,direction=d,arm=arm,order=side,
                               products_s=round(sum(weights.values()),9),estimated_delta_s=round(delta,6))


def traces(version):
    return (147,192,209) if version in (211,212) else (147,192)


def symbol(n,arm):
    if V==212 and arm:
        return f"_ZN8local_q87productILi{n}ELi{arm}EEEvPKhPK6float4Pfi"
    if V==211 and arm:
        return f"_ZN7team_q87productILi{n}ELi{arm}EEEvPKhPK6float4Pfi"
    if V==203 and arm:
        return f"_ZN5carry7productILi{n}ELi{arm}EEEvPKhPK6float4Pfi"
    unroll,blocks = ((4,3),(8,3),(16,3),(8,4))[arm]
    return (f"_Z12zippedPromptILi{n}ELi4ELi4ELi16ELi{unroll}ELi{blocks}ELb0ELi128ELb0EEvPKh"
            "PKNSt11conditionalIXeqT0_Li4EE6float4NS2_IXeqT0_Li2EE6float2fE4typeEE4typeEPfi")


def compute():
    import ncu_report as nr
    ctx = nr.load_report(f"profiles/v{V}-carry.ncu-rep")
    rg = ctx.range_by_idx(0)
    assert rg.num_actions()==36
    for i,(phase,key,pos,l,n,m) in enumerate(SAMPLES_ORDER):
        for arm in range(4):
            a = rg.action_by_idx(4*i+arm)
            assert a.name(nr.IAction.NameBase_MANGLED)==symbol(n,arm)
            def value(k):
                return a.metric_by_name(k).value()
            expected = [16,4,m//64] if V in (211,212) and arm else [4,16,m//64]
            if V==212 and arm>=2:
                expected = [4 if arm==2 else 2,16,(m+95)//96]
            assert [value("launch__grid_dim_"+d) for d in "xyz"]==expected
            assert value("launch__block_size")==((128,128,192,384)[arm] if V==212 else 128)
            assert value("inst_executed")==value(FIELDS["inst"])
            pc = "smsp__pcsamp_"
            info = {k:int(value(pc+k)) for k in ("sample_count","buffer_overflow","dropped_bytes",
                                                  "interval_cycles","aggregated_passes")}
            prefix = pc+"warps_issue_stalled_"
            info["not_issued"] = sum(value(k) for k in a.metric_names()
                                     if k.startswith(prefix) and k.endswith("_not_issued"))
            if V in (211,212):
                info["barrier_ni"] = value(prefix+"barrier_not_issued")
                info["short_ni"] = value(prefix+"short_scoreboard_not_issued")
            info["long_ni"] = value(prefix+"long_scoreboard_not_issued")
            info["noinst_ni"] = value(prefix+"no_instructions_not_issued")
            yield dict(phase=phase,projection=key,arm=arm,**info,**{k:value(v) for k,v in FIELDS.items()})

def export():
    exe = Path({203:"build/phase201/carry_q8.exe",204:"build/phase201/long_loop_q8.exe",
                211:"build/paired209/team_q8.exe",212:"build/paired209/locality_q8.exe"}[V])
    verify(exe)
    sha = digest(exe.read_bytes())
    check = Path(f"results/v{V}-check.log").read_text()
    assert "ERROR SUMMARY: 0 errors" in check and "exact cases=9 arms=4 words=17301504 per arm plus fences" in check
    if V==211:
        safety = []
        for name,summary in (("check","ERROR SUMMARY: 0 errors"),
                             ("racecheck","RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"),
                             ("synccheck","ERROR SUMMARY: 0 errors")):
            log = Path(f"results/v211-{name}.log").read_bytes()
            assert summary in log.decode()
            if name!="check":
                assert b"exact tiles=6 plus fences" in log
            safety.append(dict(tool="memcheck" if name=="check" else name,summary=summary,
                               scope="full" if name=="check" else "tile",log_sha256=digest(log),executable=sha))
        save(V,"safety",safety)
    names = [symbol(n,a) for n in (2048,4096) for a in range(4)]
    save(V,"instructions",[dict(symbol=k,instructions=n,sha256=h,executable=sha)
                           for k,(n,h) in instructions(exe,names).items()])
    save(V,"compute",list(compute()))
    events = list(timings())
    stats = list(summarize(events))
    save(V,"events",events)
    save(V,"summary",stats)
    save(V,"weighted",list(weighted(stats,traces=traces(V))))


def check():
    def table(name):
        return read(B/f"v{V}-{name}.csv")
    def same(name,rows):
        assert table(name)==[{k:str(v) for k,v in r.items()} for r in rows], name
    code = {r["symbol"]:r for r in table("instructions")}
    assert set(code)=={symbol(n,a) for n in (2048,4096) for a in range(4)}
    assert len({r["executable"] for r in code.values()})==1
    for r in read(B/"v90-instructions.csv"):
        assert code[r["symbol"]]["sha256"]==r["control"]
    if V==211:
        safety = table("safety")
        assert [(r["tool"],r["scope"]) for r in safety]==[("memcheck","full"),("racecheck","tile"),("synccheck","tile")]
        assert all("0 errors" in r["summary"] and len(r["log_sha256"])==64 for r in safety)
        assert len({r["executable"] for r in [*safety,*code.values()]})==1
    stats = list(summarize(table("events")))
    same("summary",stats)
    total = list(weighted(stats,traces=traces(V)))
    same("weighted",total)
    data = table("compute")
    for i,(phase,key,_,_,n,m) in enumerate(SAMPLES_ORDER):
        for a in range(4):
            r = data[4*i+a]
            assert (r["phase"],r["projection"],int(r["arm"]))==(phase,key,a)
            assert 0 < int(r["long_ni"]) <= int(r["not_issued"]) <= int(r["sample_count"])
            assert int(r["interval_cycles"])==1024 and int(r["buffer_overflow"])==0
            assert 0 <= int(r["noinst_ni"]) <= int(r["not_issued"]) and int(r["dropped_bytes"])==0
            if V in (211,212):
                assert 0<=int(r["barrier_ni"])+int(r["short_ni"])+int(r["long_ni"])<=int(r["not_issued"])
            assert float(r["global_st"])==256*m/4
    assert len(data)==36
    for a in range(4):
        group = [r for r in data if int(r["arm"])==a]
        print("arm",a,"medians",{k:round(median(float(r[k]) for r in group),3)
                                  for k in ("registers","issue_pct","long_scoreboard_pct","local_ld","local_st")})
        if a:
            changes = [r["change_pct"] for r in stats if r["arm"]==a and r["order"]=="all"]
            estimates = [r["estimated_delta_s"] for r in total if r["arm"]==a and r["order"]=="all"]
            print("range (%)",min(changes),max(changes),"slower",sum(x>0 for x in changes),
                  "weighted seconds",estimates)


if __name__=="__main__":
    if not __debug__ or sys.argv[1:2] not in (["203"],["204"],["211"],["212"]) or sys.argv[2:] not in ([],["export"]):
        raise SystemExit("Enable assertions and use 203|204|211|212 [export]")
    V = int(sys.argv[1])
    if sys.argv[2:]:
        export()
    check()
