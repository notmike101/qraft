"""Map source counters onto the SM86 Q6_K 16-route control."""
from collections import Counter, defaultdict
from pathlib import Path
import sys

from address195 import EXE,SHA
from issue90 import FIELDS
from opening58 import B,digest,read
from sites202 import disassemble,instances,instructions
from tiles94 import save

SYMBOL, = [r for r in read(B/"v195-instructions.csv") if "projectILi14ELi4ELi16ELi3" in r["symbol"]]
COUNTERS = ("long_scoreboard","wait","math_pipe_throttle","short_scoreboard","no_instructions")


def bucket(pc,s):
    # Offsets apply only to the pinned 1,704-instruction binary below.
    if pc < 0x650:
        return "route_setup" if pc < 0x1c0 else "setup"
    op = s.split()[0]
    if pc >= 0x5890:
        return "reduction" if op in ("FADD","FSEL","SHFL.BFLY") else "scatter_control"
    if op in ("FMUL","FFMA"):
        return op
    if op=="LDG.E.128":
        return "activation_load"
    if op.startswith("LDG"):
        return "weight_load"
    if op=="IMAD" or op=="FADD":
        assert "0x4b400000" in s or "-12582912" in s
        return "integer_product_fp32"
    if op=="HADD2.F32":
        return "half_scale"
    if pc>=0x9e0 and op.startswith(("SHF.","PRMT","LOP3")):
        if "0x5430" in s or op=="SHF.L.U32" or (op=="SHF.R.S32.HI" and "0x1a," in s):
            return "signed_code"
        return "signed_scale"
    return "loop_address_control"


def controls():
    return [r for r in read(B/"v195-compute.csv")
            if (r["gate"],r["arm"],r["index"])==("5","0","9")]


def export():
    import ncu_report as nr
    assert digest(EXE.read_bytes())==SHA
    name = SYMBOL["symbol"]
    assert instructions(EXE,[name])[name]==(1704,SYMBOL["sha256"])
    code = disassemble(EXE,[name])[name]
    ctx = nr.load_report("profiles/v206-six.ncu-rep")
    rg = ctx.range_by_idx(0)
    assert rg.num_actions()==3
    rows,groups,peaks = [],[],[]
    for i,control in enumerate(controls()):
        a = rg.action_by_idx(i)
        assert a.name(nr.IAction.NameBase_MANGLED)==name
        def val(k):
            return a.metric_by_name(k).value()
        assert [val("launch__grid_dim_"+d) for d in "xyz"]==[128,1072,1]
        assert val("launch__block_size")==128
        counts = instances(a.metric_by_name("inst_executed"))
        base = min(counts)
        assert sum(counts.values())==int(control["inst"])==val(FIELDS["inst"])
        assert all(a.sass_by_pc(base+pc).strip().split()[0]==code[pc].split()[0]
                   for pc in (0x650,0x9e0,0xad0,0x2610,0x4820,0x5890))
        pre = "smsp__pcsamp_warps_issue_stalled_"
        metrics = {k[len(pre):-len("_not_issued")]:a.metric_by_name(k) for k in a.metric_names()
                   if k.startswith(pre) and k.endswith("_not_issued")}
        sums = defaultdict(Counter)
        for pc,v in counts.items():
            offset = pc-base
            sums[bucket(offset,code[offset])]["inst"] += v
        for key,metric in metrics.items():
            if not metric.value():
                continue
            data = instances(metric)
            for pc,v in data.items():
                if v:
                    offset = pc-base
                    g = sums[bucket(offset,code[offset])]
                    g[key] += v
                    g["not_issued"] += v
            if key=="long_scoreboard":
                for pc,v in Counter(data).most_common(12):
                    offset = pc-base
                    peaks.append(dict(window=i,offset=hex(offset),op=code[offset],
                                      group=bucket(offset,code[offset]),long_scoreboard=v))
        for group,c in sorted(sums.items()):
            groups.append(dict(window=i,group=group,inst=c["inst"],not_issued=c["not_issued"],
                               **{k:c[k] for k in COUNTERS}))
        rows.append(dict(window=i,active_warps=counts[base+0x650]//2,
                         interval=int(val("smsp__pcsamp_interval_cycles")),
                         dropped=int(val("smsp__pcsamp_dropped_bytes")),
                         overflow=int(val("smsp__pcsamp_buffer_overflow")),
                         not_issued=sum(m.value() for m in metrics.values()),
                         **{k:metrics[k].value() for k in COUNTERS},
                         **{k:val(v) for k,v in FIELDS.items()}))
    save(206,"sites",groups)
    save(206,"hot",peaks)
    save(206,"compute",rows)

def check():
    sites = read(B/"v206-sites.csv")
    hot = read(B/"v206-hot.csv")
    data = read(B/"v206-compute.csv")
    assert len(data)==3 and len(hot)==36 and len(sites)==39
    live, = [r for r in read(B/"v201-instructions.csv") if r["symbol"]==SYMBOL["symbol"]]
    assert live["sha256"]==SYMBOL["sha256"]
    for i,(r,c) in enumerate(zip(data,controls(),strict=True)):
        assert int(r["window"])==i and int(r["interval"])==1024
        assert int(r["dropped"])==int(r["overflow"])==0
        assert int(float(r["inst"]))==int(c["inst"]) and int(r["registers"])==166
        n = int(r["active_warps"])
        assert n%512==0 and n//512<=1072
        panel = {s["group"]:s for s in sites if int(s["window"])==i}
        assert len(panel)==13
        for key in ("inst","not_issued",*COUNTERS):
            assert sum(int(s[key]) for s in panel.values())==float(r[key])
        for group,count in (("FMUL",1024),("FFMA",1024),("half_scale",8),
                            ("integer_product_fp32",128),("activation_load",64),("weight_load",40)):
            assert int(panel[group]["inst"])==n*count
        top = [s for s in hot if int(s["window"])==i]
        assert len(top)==12 and len({s["offset"] for s in top})==12
        print("window",i,"pairs",n//512,"top",[(s["offset"],s["long_scoreboard"]) for s in top[:4]])
    for g in sorted({s["group"] for s in sites}):
        group = [s for s in sites if s["group"]==g]
        print(g,*(round(100*sum(int(s[k]) for s in group)/sum(float(r[k]) for r in data),3)
                  for k in ("inst","not_issued","long_scoreboard")))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions and use optional export")
    if sys.argv[1:]:
        export()
    check()
