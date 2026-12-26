"""Two fresh processes timing full-batch Q8 projections in alternating orders."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

from opening58 import B, digest, read, write

SHAPES = {
    "ssm_out": (4096,2048,4096),
    "hc_attn_down_inject": (8192,260,8192),
    "hc_attn_up": (256,8192,260),
    "ffn_up_shexp": (2048,512,2048),
    "ffn_down_shexp": (512,2048,512),
}


def export():
    rows = []
    for tag in "ab":
        base = Path("results", f"v58-shapes-{tag}")
        meta = json.loads(base.with_suffix(".hash").read_text(encoding="utf-8-sig"))
        sha = meta["Hash"].lower()
        assert sha == digest(Path(meta["Path"]).read_bytes())
        for row in read(base.with_suffix(".csv")):
            rows.append(dict(run=tag, **row))
    write("projection", rows)


def check():
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    layouts = {}
    seen = set()
    for r in read(B/"v58-projection.csv"):
        key = r["key"].split(".")[2]
        assert r["key"] == f"blk.0.{key}.weight"
        n,m,pitch,b,step,arm = [int(r[k]) for k in ("n","m","pitch","batch","pass","arm")]
        assert (n,m,pitch)==SHAPES[key] and int(r["exact"])==b*m
        assert r["run"] in "ab" and b in (256,240,64) and 0<=step<8
        assert 0<=arm<(6 if m==260 else 10) and float(r["us"])>0
        layout = tuple(int(r[k]) for k in ("rows","tokens","unroll","stripe","blocks"))
        assert layouts.setdefault((key,arm),layout)==layout
        trial = (key,b,arm,r["run"],step)
        assert trial not in seen
        seen.add(trial)
        groups[key,b][arm][r["run"],step%2].append(float(r["us"]))
    assert len(seen)==46*3*2*8

    print("batch, projection, arm, reference us, test us, median and worst reduction %")
    for (key,b), arms in groups.items():
        assert all(len(v)==4 and all(len(a)==4 for a in v.values()) for v in arms.values())
        def reductions(arm):
            return [100*(1-median(v)/median(arms[0][order])) for order,v in arms[arm].items()]
        selected = SELECT[key][b==240] if b!=64 else max(arms, key=lambda arm:min(reductions(arm)))
        gains = reductions(selected)
        assert min(gains)>0
        def speed(arm):
            return median(median(v) for v in arms[arm].values())
        print(b, key, selected, *(round(x,2) for x in (speed(0),speed(selected),median(gains),min(gains))))
    return layouts


SELECT = {
    "ssm_out": (3,3), "hc_attn_down_inject": (1,1), "hc_attn_up": (3,3),
    "ffn_up_shexp": (1,9), "ffn_down_shexp": (8,8),
}

METRICS = dict(elapsed_ns="gpu__time_duration.sum", dram_read="dram__bytes_read.sum",
               dram_write="dram__bytes_write.sum", inst="smsp__inst_executed.sum",
               global_ld="l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
               global_st="l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
               local_ld="l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
               registers="launch__registers_per_thread",
               occupancy_pct="sm__warps_active.avg.pct_of_peak_sustained_active",
               sm_pct="sm__throughput.avg.pct_of_peak_sustained_elapsed")


def counters(layouts):
    rows = []
    source = json.loads(Path("results/v58-shapes-a.hash").read_text(encoding="utf-8-sig"))
    for key, tag in zip(SHAPES, ("ssm","hc-down","hc-up","ffn-up","ffn-down"), strict=True):
        base = Path("profiles", "v58-q8-"+tag)
        meta = json.loads(base.with_suffix(".hash").read_text(encoding="utf-8-sig"))
        assert meta["Hash"]==source["Hash"]
        variant = SELECT[key][0]
        args = json.loads(base.with_suffix(".args").read_text(encoding="utf-8-sig"))
        assert args==[f"blk.0.{key}.weight",str(variant)]
        units, control, test = read(Path(str(base)+"-raw.csv"))
        assert units["gpu__time_duration.sum"]=="ns"
        n,m,pitch = SHAPES[key]
        params = (*layouts[key,variant],0,n,pitch)
        assert test["Kernel Name"].startswith("void staticPrompt<"+", ".join(map(str,params))+">")
        assert control["Kernel Name"].startswith("void packedMatrix<")
        assert test["Process ID"]==control["Process ID"]
        for arm,row in ((0,control),(variant,test)):
            assert row["Block Size"]=="(128, 1, 1)" and row["CC"]=="8.6"
            rows.append(dict(key=key, arm=arm, grid=row["Grid Size"],
                             **{k:row[v].replace(",","") for k,v in METRICS.items()}))
    write("compute",rows)


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("enable assertions and pass export only for local raw data")
    if sys.argv[1:]:
        export()
    layouts = check()
    if sys.argv[1:]:
        counters(layouts)
    rows = read(B/"v58-compute.csv")
    assert len(rows)==10
    assert {(r["key"],int(r["arm"])) for r in rows}=={(k,a) for k in SHAPES for a in (0,SELECT[k][0])}
    for row in rows:
        assert all(float(row[k])>0 for k in METRICS if k not in ("local_ld","dram_write"))
        assert int(row["dram_write"])>=0
        assert int(row["local_ld"])==0
