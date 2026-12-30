"""Compare clocks over unprofiled prefill. Keep profiled kernel windows independent."""
from contextlib import closing
from statistics import median
import re
import sqlite3
import sys

from clocks68 import check as check_clocks, samples, summarize
from opening58 import B, read
from session69 import BASE, save
from trials69 import RUNS

SHAPES = (("zippedPrompt",4,16,192),("zippedPrompt",4,16,128),("zippedPrompt",4,16,32),
          ("deltaGroup",256,1,1),("routedTile",32,1120,1),("matrixExpert",64,1120,1))


def periods(data,runs=RUNS):
    for name,agent,on in runs:
        group = [r for r in data if r["label"]==name and r["phase"]=="prefill"]
        start,end = [float(r["seconds"]) for r in (group[0],group[-1])]
        assert end-start>60
        for zone,center in (("early",start+5),("middle",(start+end)/2),("late",end-5)):
            selected = [r for r in group if abs(float(r["seconds"])-center)<=5]
            assert len(selected)>=15
            def mid(key):
                return median(float(r[key]) for r in selected)
            yield dict(label=name,phase=zone,samples=len(selected),sm_mhz=mid("sm_mhz"),gpu_pct=mid("gpu_pct"),
                       mem_mhz=mid("mem_mhz"),core_c=mid("core_c"),watts=mid("watts"),
                       thermal=sum(int(r["sw_thermal"]) for r in selected))


def shapes(base=BASE,shapes=SHAPES,aliases=None):
    # Match grid dimensions and short name. The sample is taken
    # from one profiled CUDA run, with no alignment to other processes.
    uri = base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        start,end = db.execute("""SELECT min(start),max(end) FROM NVTX_EVENTS
                  WHERE text='prefill layer sweep'""").fetchone()
        for zone,center in (("early",start+5e9),("middle",(start+end)/2),("late",end-5e9)):
            bins = {key:[] for key in shapes}
            for *shape,duration in db.execute("""SELECT s.value,k.gridX,k.gridY,k.gridZ,k.end-k.start
                    FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
                    WHERE k.start>=? AND k.end<=?""",(center-5e9,center+5e9)):
                if aliases:
                    shape[0] = aliases.get(shape[0],shape[0])
                key=tuple(shape)
                if key in bins:
                    bins[key].append(duration)
            for (kernel,x,y,z),times in bins.items():
                assert times
                times.sort()
                yield dict(phase=zone,kernel=kernel,x=x,y=y,z=z,calls=len(times),median_ns=median(times),
                           p10_ns=times[len(times)//10],p90_ns=times[len(times)*9//10])


# Number of projections of each shape per position in the 40-layer backbone.
PROJECTIONS = {(2048,12288):30,(2048,8192):10,(4096,2048):40,(256,8192):80,
               (8192,260):80,(2048,512):80,(512,2048):40}


def products(base=BASE,version=69):
    # Short names and grids conflate different K sizes. Recover them from
    # each launch signature. Count only live columns of the padded 260 case.
    uri = base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        scans = list(db.execute("""SELECT start,end FROM NVTX_EVENTS
                  WHERE text='prefill layer sweep' ORDER BY start"""))
        spans = read(B/f"v{version}-sweeps.csv")
        assert scans and len(scans)==len(spans)
        for (a,b),span in zip(scans,spans,strict=True):
            bins = {key:[0,0,0] for key in PROJECTIONS}
            for name,x,y,z,calls,ns in db.execute("""SELECT s.value,k.gridX,k.gridY,k.gridZ,
                    count(*),sum(k.end-k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k
                    JOIN StringIds s ON s.id=k.demangledName WHERE k.start>=? AND k.end<=?
                    AND (s.value LIKE 'void signed_fold::signedFold%' OR s.value LIKE 'void byte_q8::product%' OR s.value LIKE 'void zippedPrompt%' OR s.value LIKE 'void prompt_fold::projection%'
                         OR s.value LIKE '%packed_norm::downActivated(%'
                         OR s.value LIKE '%packed_norm::parityDown(%'
                         OR s.value LIKE '%packed_norm::parityUp<%'
                         OR s.value LIKE '%first_rows::project<%'
                         OR s.value LIKE '%packed_norm::upCombined(%') GROUP BY 1,2,3,4""",(a,b)):
                params = re.findall(r"\(int\)(\d+)",name)
                if "first_rows::project<" in name:
                    # Logical output positions. The fixed grid exits early on padded tiles.
                    assert version in (192,219,220) and (x,y,z)==(4,16,192)
                    inputs,outputs,tile = 2048,12288,16
                elif "packed_norm::downActivated(" in name or "packed_norm::parityDown(" in name:
                    assert (x,y,z)==(1,32,17)
                    inputs,outputs,tile = 8192,260,8
                elif "signed_fold::signedFold<" in name:
                    assert len(params)==2 and params[1]=="4"
                    if version in (192,219,220):
                        assert params[0]=="2048" and (x,y,z)==(8,128,4)
                    else:
                        assert (x,y)==(4,16)
                    inputs,outputs,tile = int(params[0]),16*x*z,16
                elif "byte_q8::product<" in name:
                    assert len(params)==2 and params[1]=="5" and (x,y)==(4,16)
                    inputs,outputs,tile = int(params[0]),16*x*z,16
                elif "packed_norm::upCombined(" in name or "packed_norm::parityUp<" in name:
                    assert (x,y,z)==(512,16,1)
                    inputs,outputs,tile = 256,8192,16
                else:
                    inputs = int(params[0])
                    tile = int(params[1 if "prompt_fold::" in name else 3])
                    outputs = 260 if inputs==8192 else 16*x*z
                counts = bins[inputs,outputs]
                counts[0] += calls
                counts[1] += calls*y*tile
                counts[2] += ns
            for (k,m),(calls,rows,ns) in bins.items():
                yield dict(start_token=span["start_token"],inputs=k,outputs=m,calls=calls,
                           rows=rows,products=rows*k*m,elapsed_ns=ns)


def check_products(version=69):
    data = read(B/f"v{version}-products.csv")
    names = ("zippedPrompt","projection","prompt_fold::projection","downActivated","upCombined")
    if version in (192,219,220):
        names += ("parityDown","parityUp","signedFold")
    if version==179:
        names += ("signedFold",)
    if version in (142,143,149,169):
        names += ("product",)
    prior = [r for r in read(B/f"v{version}-shapes.csv") if r["kernel"] in names or
             (version in (192,219,220) and r["kernel"]=="project" and
              (r["grid_x"],r["grid_y"],r["grid_z"])==("4","16","192"))]
    scans = read(B/f"v{version}-sweeps.csv")
    assert len(data)==len(scans)*len(PROJECTIONS)
    for span in scans:
        batch = [r for r in data if r["start_token"]==span["start_token"]]
        assert [(int(r["inputs"]),int(r["outputs"])) for r in batch]==list(PROJECTIONS)
        for key,r in zip(PROJECTIONS,batch,strict=True):
            assert int(r["rows"])==int(span["chunks"])*256*PROJECTIONS[key]
            assert int(r["products"])==int(r["rows"])*key[0]*key[1]
            assert 0<int(r["calls"])<=int(r["rows"]) and int(r["elapsed_ns"])>0
        for col in ("calls","elapsed_ns"):
            assert sum(int(r[col]) for r in batch)==sum(
                int(r[col]) for r in prior if r["start_token"]==span["start_token"])
    for shape in PROJECTIONS:
        group = [r for r in data if (int(r["inputs"]),int(r["outputs"]))==shape]
        print(shape,"trillion logical products, GPU seconds",round(sum(int(r["products"]) for r in group)/1e12,3),
              round(sum(int(r["elapsed_ns"]) for r in group)/1e9,3))


def check(version=69,runs=RUNS,flag="four_chunks",shapes=SHAPES):
    check_products(version)
    check_clocks(version,runs,flag)
    windows=read(B/f"v{version}-thermal.csv")
    for r,old in zip(periods(read(B/f"v{version}-clocks.csv"),runs),windows,strict=True):
        assert {k:str(v) for k,v in r.items()}==old
    costs=read(B/f"v{version}-periods.csv")
    for zone in ("early","middle","late"):
        subset = [r for r in windows if r["phase"]==zone]
        measured = [r for r in costs if r["phase"]==zone]
        assert len(subset)==len(runs)
        assert [(r["kernel"],int(r["x"]),int(r["y"]),int(r["z"])) for r in measured]==list(shapes)
        assert all(int(r["calls"])>0 and 0<int(r["p10_ns"])<=float(r["median_ns"])<=int(r["p90_ns"])
                   for r in measured)
        print(zone,"clock, C, W, samples reporting SW thermal, samples",
              *(median(float(r[k]) for r in subset) for k in ("sm_mhz","core_c","watts")),
              *(sum(int(r[k]) for r in subset) for k in ("thermal","samples")))
        print("separate trace, medians in us",[float(r["median_ns"])/1e3 for r in measured])


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("clocks",list(samples(69,RUNS)))
        data=read(B/"v69-clocks.csv")
        save("clock-summary",list(summarize(data,RUNS,"four_chunks")))
        save("thermal",list(periods(data)))
        save("periods",list(shapes()))
        save("products",list(products()))
    else:
        assert len(sys.argv)==1
    check()
