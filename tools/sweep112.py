"""Price the Q6_K trial and compare its scale with observed control variation."""
from statistics import median
import sys

from opening58 import B, read
from request_pairs import starts
from sweep108 import unprofiled


def trace():
    original = read(B/"v110-windows.csv")
    candidate = read(B/"v112-windows.csv")
    print("Systems control minus candidate (seconds). Columns partition the sweep.")
    print("start     Q5 windows   Q6 windows   outside windows    sweep")
    for a,b in zip(read(B/"v105-sweeps.csv"),read(B/"v112-sweeps.csv"),strict=True):
        start = a["start_token"]
        assert b["start_token"]==start
        def partition(windows,span):
            values = []
            for bit,n in (("5",14),("6",24)):
                selected = [int(r["span_ns"]) for r in windows if r["start_token"]==start and r["down"]==bit]
                assert len(selected)==int(span["chunks"])//6*n
                values.append(sum(selected))
            total = int(span["span_ns"])
            assert total>sum(values)
            return [*values,total-sum(values),total]
        print(start,*(round((x-y)/1e9,6) for x,y in zip(partition(original,a),partition(candidate,b),strict=True)))


def narrow():
    """Partition width-one and width-two target ranges without double-counting streams."""
    groups = {
        "inputs": ("jointPanel","narrowInput","subwarpInput"),
        "gates": ("tiledGate","singleGate","coldGate"),
        "downs": ("jointDown","panelDown","weighted"),
        "heads": ("tileHead","signedHead"),
        "copyPlanes": ("copyPlanes",),
        "overlap": ("overlap",),
    }
    kernels = [k for names in groups.values() for k in names]
    assert len(kernels)==len(set(kernels))
    print("Narrow target ranges, seconds. Only columns after busy partition GPU activity.")
    print("version width rounds target span busy",*groups,"other")
    for version in (105,112):
        targets = read(B/f"v{version}-targets.csv")
        costs = read(B/f"v{version}-verification.csv")
        for widths,count in (((1,),944),((2,),889),((1,2),1833)):
            rows = [r for r in targets if int(r["width"]) in widths]
            assert len(rows)==count
            duration,span,busy = (sum(int(r[k]) for r in rows) for k in ("target_ns","span_ns","busy_ns"))
            selected = [r for r in costs if int(r["width"]) in widths]
            assert sum(int(r["exclusive_ns"]) for r in selected)==busy
            if len(widths)==2:
                assert set(kernels)<={r["kernel"] for r in selected}
            parts = [sum(int(r["exclusive_ns"]) for r in selected if r["kernel"] in names)
                     for names in groups.values()]
            assert sum(parts)<=busy<=span
            print(version,"+".join(map(str,widths)),count,
                  *(round(ns/1e9,5) for ns in (duration,span,busy,*parts,busy-sum(parts))))


def controls():
    import trials105
    import trials108
    import trials112
    for agent in (False,True):
        prefill = []
        print("Review" if agent else "Fixed","v105 settings, no clock adjustment")
        for series,keep in ((trials105.PAIRS,True),(trials108.PAIRS,False),(trials112.PAIRS,False)):
            power = {r["label"]:r for r in read(B/f"v{series.version}-power.csv")}
            selected = [(name,rows) for name,case,on,rows in starts(series) if case==agent and keep==on]
            assert len(selected)==2
            for name,rows in selected:
                for row in rows:
                    assert row["prompt_taps"]=="1" and row.get("lane_delta","0")==row.get("fold_q6","0")=="0"
                seconds = float(rows[0]["prefill_ms"])/1000
                prefill.append(seconds)
                print(name,round(seconds,4),"s",power[name]["mean_mhz"],"MHz")
        print("Six starts, three binaries, min/median/max/range s",
              *(round(f(prefill),4) for f in (min,median,max)),round(max(prefill)-min(prefill),4))
    unprofiled(trials112.PAIRS)


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["trace"]):
        raise SystemExit("Enable assertions. Use trace to inspect only the profiles.")
    trace()
    narrow()
    if len(sys.argv)==1:
        controls()
