"""Price repeated Q8 conversions from Nsight Compute counts and v209 Systems."""
from statistics import median
import sys

from issue90 import SAMPLES_ORDER
from opening58 import B,read


def prices():
    records = read(B/"v202-sites.csv")
    captures = read(B/"v202-captures.csv")
    weights = read(B/"v209-products.csv")
    for phase,name,token,layer,n,m in SAMPLES_ORDER:
        def exact(r):
            return (r["phase"],r["projection"],int(r["token"]),int(r["layer"]),
                    int(r["inputs"]),int(r["outputs"]))==(phase,name,token,layer,n,m)
        counts = []
        for rep in ("fixed","pc"):
            sites = {r["site"]:int(r["instructions"]) for r in records if exact(r) and r["report"]==rep}
            cap, = [r for r in captures if exact(r) and r["report"]==rep]
            assert sum(sites.values())==int(cap["instructions"])
            counts.append(sites)
        assert counts[0]==counts[1]
        start = {"early":0,"middle":79872,"late":153088}[phase]
        sweep, = [r for r in weights if (int(r["start_token"]),int(r["inputs"]),int(r["outputs"]))==(start,n,m)]
        assert int(sweep["rows"])==256*int(sweep["calls"])
        # 256 positions with 4 rows x 16 positions per warp. One vector
        # per output row and 128 features for both codes and scales.
        warps = 4*m
        vectors = 4*(n//128)*warps
        code = sum(sites[k] for k in ("code0","code1","code_expand","code_load"))
        scale = sum(sites[k] for k in ("scale0","scale_expand","scale_load"))
        assert code==scale==5*vectors
        for arm in (1,2,3):
            # Ideal one 128-bit shared load per warp and one shared store
            # per producer. Scale writes use a single lane. Price only
            # conversions and global loads, leaving byte extraction unchanged.
            shared = vectors*5//4*(1 if arm==1 else 2)
            sync = (n//512)*warps*(1 if arm==3 else 2)
            gross = (code+(scale if arm!=1 else 0))*3//4
            budget = gross-shared-sync
            assert 0<budget<sum(sites.values())
            yield name,arm,int(sweep["elapsed_ns"])*budget/sum(sites.values())/1e9


def report():
    rows = list(prices())
    assert len(rows)==27
    for arm in (1,2,3):
        print(arm,"instruction-proportional seconds by projection",
              {key:round(sum(s for k,a,s in rows if a==arm and k==key),5) for key in ("gdn","qsa","out")},
              "total",round(sum(s for _,a,s in rows if a==arm),5))


def measured(version):
    records = read(B/f"v{version}-compute.csv")
    results = read(B/f"v{version}-summary.csv")
    for key in ("gdn","qsa","out"):
        for arm in (0,1,2,3):
            def matches(row):
                return int(row["arm"])==arm and row["projection"]==key
            group = list(filter(matches,records))
            assert len(group)==3
            fields = "inst global_ld l2_read dram_read registers occupancy_pct issue_pct local_ld local_st barrier_ni short_ni long_ni not_issued".split()
            print(key,arm,{k:round(median(float(r[k]) for r in group),3) for k in fields})
            if arm:
                by_order = {}
                for order in ("all","control_first","candidate_first"):
                    shifts = [float(r["change_pct"]) for r in results if matches(r) and r["order"]==order]
                    assert len(shifts)==6
                    by_order[order] = round(median(shifts),4)
                print("median time change %",by_order)


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["price"],["212"]):
        raise SystemExit("Enable assertions. Use price for the screening estimate alone.")
    report()
    if sys.argv[1:]!=["price"]:
        measured(212 if sys.argv[1:] else 211)
