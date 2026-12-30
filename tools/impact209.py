"""Compare the three prefill sweeps in the v147 and v209 Systems captures."""
from statistics import median

from opening58 import B,read
from session209 import check

ROUTED = {"gate_panel","down","route_lists"}


def total(rows,key):
    return sum(int(r[key]) for r in rows)


def summarize(version):
    sweeps = read(B/f"v{version}-sweeps.csv")
    timeline = [r for r in read(B/f"v{version}-timeline.csv") if int(r["version"])==version]
    windows = read(B/f"v{version}-stages.csv")
    assert [int(r["chunks"]) for r in sweeps]==[312,286,153]
    print(version,"H2D bytes",total(sweeps,"h2d_bytes"))
    for sweep in [*sweeps,None]:
        def subset(rows):
            return [r for r in rows if not sweep or r["start_token"]==sweep["start_token"]]
        spans = subset(sweeps)
        kernels = subset(timeline)
        stages = subset(windows)
        routed = [r for r in kernels if r["family"] in ROUTED]
        assert total(kernels,"wall_ns")==total(spans,"span_ns")
        assert total(kernels,"alone_ns")+total(kernels,"with_copy_ns")==total(spans,"span_ns")
        assert total(spans,"h2d_ns")==total(spans,"h2d_overlap_ns")+total(spans,"h2d_outside_ns")
        assert total(stages,"span_ns")+total(stages,"overlap_ns")-total(stages,"gap_ns")==total(routed,"summed_ns")
        print(sweep["start_token"] if sweep else "total","seconds")
        for group,keys in [(spans,("span_ns","h2d_ns","h2d_overlap_ns","h2d_outside_ns")),
                           (routed,("summed_ns","alone_ns","with_copy_ns")),
                           (stages,("span_ns","inputs_ns","gate32_ns","gate16_ns","down16_ns"))]:
            print(" ".join(f"{k[:-3]}={total(group,k)/1e9:.6f}" for k in keys))
        for family in ("gate_panel","down","route_lists","q8","attention"):
            rows = [r for r in kernels if r["family"]==family]
            print(family,"summed / alone",*(round(total(rows,k)/1e9,6) for k in ("summed_ns","alone_ns")))
    return windows


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    check()
    pairs = list(zip(summarize(147),summarize(209),strict=True))
    def layout(row):
        return row["chunks"],row["gate"],row["down"]
    for key in sorted({layout(a) for a,b in pairs}):
        group = [(a,b) for a,b in pairs if layout(a)==key]
        def ratio(a,b):
            return 100*(int(b["span_ns"])/int(a["span_ns"])-1)
        changes = [ratio(a,b) for a,b in group]
        print(key,len(changes),"faster",sum(x<0 for x in changes),"median %",round(median(changes),4),
              "delta ms",sum(int(b["span_ns"])-int(a["span_ns"]) for a,b in group)/1e6)
