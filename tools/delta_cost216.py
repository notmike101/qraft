"""Scale recurrent step differences to measured v147/v209 sweep coverage."""
from statistics import median
import sys

from opening58 import B,read
from taps104 import CASES
from tiles94 import save


def prices(v):
    data = read(B/f"v{v}-step.csv")
    for base in (147,209):
        timeline = [r for r in read(B/f"v{base}-timeline.csv")
                    if int(r["version"])==base and r["family"] in ("recurrence","prompt_taps","gated")]
        for seed in (v,v+1):
            for group in (0,1):
                for arm in (1,2,3):
                    total = alone = delta = 0
                    weighted = [0.,0.,0.]
                    for (token,layer),start in zip(CASES,(0,79872,153088),strict=True):
                        spans = [r for r in timeline if int(r["start_token"])==start]
                        assert len(spans)==3 and len({r["calls"] for r in spans})==1
                        calls = int(spans[0]["calls"])
                        total += calls
                        sole = sum(int(r["alone_ns"]) for r in spans)
                        alone += sole
                        def times(a):
                            values = [float(r["us"]) for r in data if int(r["token"])==token
                                      and int(r["layer"])==layer and int(r["seed"])==seed and int(r["arm"])==a]
                            assert len(values)==24
                            return median(values)
                        old = times(group*4)
                        new = times(group*4+arm)
                        delta += calls*(old-new)
                        # Apply ratios to ordinary controls only. Packed group deltas
                        # are incremental, normalized to the same ordinary baseline.
                        weighted[0] += sole*(old-new)/times(0)
                        weighted[1] += sole*(times(0)-new)/times(0)
                        weighted[2] += sole*(times(0)-old)/times(0)
                    assert total==22530 and abs(weighted[1]-weighted[0]-weighted[2])<.001
                    yield dict(trace=base,seed=seed,control=group*4,arm=group*4+arm,calls=total,
                               sole_ns=alone,saved_us=round(delta,3),
                               sole_scaled_s=round(weighted[0]/1e9,6),vs_original_s=round(weighted[1]/1e9,6))


def check(v,export):
    rows = list(prices(v))
    if export:
        save(v,"weights",rows)
    assert read(B/f"v{v}-weights.csv")==[{k:str(x) for k,x in r.items()} for r in rows]
    for arm in (1,2,3,5,6,7):
        group = [r for r in rows if r["arm"]==arm]
        assert len(group)==4
        print(v,arm,"alone",group[-1]["sole_ns"]/1e9,"increment vs group, vs ordinary (s)",
              *(round(f(r[k] for r in group),5) for k in ("sole_scaled_s","vs_original_s") for f in (min,max)))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Optional export.")
    for v in (216,217):
        check(v,bool(sys.argv[1:]))
