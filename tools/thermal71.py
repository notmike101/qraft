"""Cross-check clock windows and critical projections in separate fused-panel runs."""
import sys
from clocks68 import samples, summarize
from opening58 import B, read
from session71 import BASE, save
from trials71 import RUNS
import thermal69

SHAPES = (*thermal69.SHAPES[:4],("panelProjection",64,560,1),thermal69.SHAPES[-1])



def windows(data,runs=RUNS,flag='fused'):
    # Use only observed time between the first and last in-window polls.
    # A clock integral is a sensitivity check, not an instruction counter.
    for label,agent,on in runs:
        group = [r for r in data if r["label"]==label and r["phase"]=="prefill"]
        times = [float(r["seconds"]) for r in group]
        dt = [b-a for a,b in zip(times,times[1:])]
        assert min(dt)>0 and max(dt)<2
        def area(column):
            y = [float(r[column]) for r in group]
            return sum(t*(a+b)/2 for t,a,b in zip(dt,y[:-1],y[1:],strict=True))
        span = sum(dt)
        yield dict(label=label,case="agent" if agent else "fixed",**{flag:int(on)},
                   polls=len(group),observed_s=round(span,6),mean_mhz=round(area("sm_mhz")/span,3),
                   ghz_s=round(area("sm_mhz")/1000,4),mean_watts=round(area("watts")/span,3),
                   board_kj=round(area("watts")/1000,4),initial_c=group[0]["core_c"],
                   mean_gpu=round(area("gpu_pct")/span,4))


def compare(version=71,runs=RUNS,flag="fused"):
    data = list(windows(read(B/f"v{version}-clocks.csv"),runs,flag))
    assert [{k:str(v) for k,v in r.items()} for r in data]==read(B/f"v{version}-power.csv")
    for i in range(0,len(data),2):
        group = data[i:i+2]
        a,b = sorted(group,key=lambda r:r[flag])
        assert a["case"]==b["case"] and (a[flag],b[flag])==(0,1)
        print(b["label"],"percent change in observed span, SM MHz, GHz s and kJ",
              *(round(100*(b[k]/a[k]-1),3) for k in ("observed_s","mean_mhz","ghz_s","board_kj")))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("clocks",list(samples(71,RUNS)))
        data=read(B/"v71-clocks.csv")
        save("clock-summary",list(summarize(data,RUNS,"fused_panel")))
        save("power",list(windows(data)))
        save("thermal",list(thermal69.periods(data,RUNS)))
        save("periods",list(thermal69.shapes(BASE,SHAPES)))
        save("products",list(thermal69.products(BASE,71)))
    else:
        assert len(sys.argv)==1
    thermal69.check(71,RUNS,"fused_panel",SHAPES)
    compare()
