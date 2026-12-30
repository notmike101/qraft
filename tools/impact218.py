"""Separate sampled kernel time, sole occupancy, the joined step and clean request times."""
from statistics import mean,stdev
import sys

from opening58 import B,read
from request_pairs import starts,stream,follow
from session218 import check
from trials218 import PAIRS


def trace(study=218,validate=check):
    validate()
    joined = read(B/f"v{study}-joined.csv")
    for v in (147,study):
        timeline = [r for r in read(B/f"v{v}-timeline.csv") if int(r["version"])==v]
        steps = [r for r in joined if int(r["version"])==v]
        windows = read(B/f"v{v}-stages.csv")
        def seconds(group,k):
            return sum(int(r[k]) for r in group)/1e9
        def report(sweeps):
            keys = {r["start_token"] for r in sweeps}
            def select(rows):
                return [r for r in rows if r["start_token"] in keys]
            assert len(select(steps))==30*sum(int(r["chunks"]) for r in sweeps)
            def sole(families):
                return seconds([r for r in select(timeline) if r["family"] in families],"alone_ns")
            print(v,sweeps[0]["start_token"] if len(keys)==1 else "all",
                  "wall",seconds(sweeps,"span_ns"),"joined",seconds(select(steps),"joined_ns"),
                  "sole recurrent",sole(("prompt_taps","recurrence","gated")),
                  "routed span",seconds(select(windows),"span_ns"),
                  "sole routed",sole(("gate_panel","down","route_lists")),
                  "sole Q8",sole(("q8",)),"exposed H2D",seconds(sweeps,"h2d_outside_ns"))
        sweeps = read(B/f"v{v}-sweeps.csv")
        for sweep in sweeps:
            report([sweep])
        report(sweeps)
        print(v,"H2D bytes",sum(int(r["h2d_bytes"]) for r in sweeps))


def requests(series=PAIRS):
    study = series.version
    runs = list(starts(series))
    power = {r["label"]:r for r in read(B/f"v{study}-power.csv")}
    clocks = read(B/f"v{study}-clock-summary.csv")
    assert len(power)==len(runs)==8
    for agent in (False,True):
        group = [r for r in runs if r[1]==agent]
        print("Review" if agent else "Fixed")
        for name,_,on,turns in group:
            p = power[name]
            r = turns[0]
            assert int(p["lane_delta"])==on
            print(name,"clock MHz",p["mean_mhz"],"energy kJ",p["board_kj"],"visible",round(stream(turns),4),
                  "follow",round(follow(turns[1:]),4) if agent else "-",
                  "free MiB",round(min(int(t["free"]) for t in turns)/2**20,3))
        for i in (0,2):
            (l,_,off,c),(r,_,on,t) = sorted(group[i:i+2],key=lambda x:x[2])
            assert on and not off
            for a,b in zip(c,t,strict=True):
                for k in ("output_ids_sha256","expert_bytes","kv_bytes","accepted","rounds","rollbacks","visible","eos"):
                    assert a[k]==b[k]
            dc,dt = (float(x[0]["prefill_ms"])/1000 for x in (c,t))
            fc,ft = (float(power[x]["mean_mhz"]) for x in (l,r))
            print("prefill saved s, clock delta MHz, elapsed times clock change %",
                  round(dc-dt,4),round(ft-fc,2),round(100*(dt*ft/(dc*fc)-1),4))
        for on in (False,True):
            trials = [rows for _,_,state,rows in group if state==on]
            assert len(trials)==2
            for k in ("load_ms","tokenize_ms","prefill_ms","ttft_ms","process_s"):
                cells = [float(t[0][k]) for t in trials]
                print(int(on),k,"mean / sample SD",round(mean(cells),4),round(stdev(cells),4))
    for phase in ("prefill","first_reply"):
        data = [r for r in clocks if r["phase"]==phase]
        assert len(data)==8
        print(phase,{k:sum(int(r[k]) for r in data) for k in ("samples","idle","sw_thermal","hw_thermal","power")})


if __name__=="__main__":
    options = sys.argv[1:]
    if options[:1]==["220"]:
        from session220 import check
        from trials220 import PAIRS
        options = options[1:]
    elif options[:1]==["219"]:
        from session219 import check
        from trials219 import PAIRS
        options = options[1:]
    if not __debug__ or options not in ([],["trace"]):
        raise SystemExit("Enable assertions. Use trace to omit clean requests.")
    trace(PAIRS.version,check)
    if not options:
        requests(PAIRS)
