"""Locate Q8 stall samples by instruction. Requires ncu_report only for export."""
from collections import Counter, defaultdict
from pathlib import Path
import re
import subprocess
import sys

from basalt70 import instructions
from issue90 import SAMPLES, SAMPLES_ORDER
from opening58 import B, digest, read
from tiles94 import save

EXE = Path("build/phase201/replay_q8.exe")
REPORTS = ("pc","fixed")
REASONS = ("long_scoreboard","wait","math_pipe_throttle","dispatch_stall","short_scoreboard")
START = {0x610:"code0",0x620:"code1",0x630:"scale0",0x640:"input0"}


def verify(exe=EXE):
    refs = {r["symbol"]:r["control"] for r in read(B/"v90-instructions.csv")}
    live = {r["symbol"]:r["sha256"] for r in read(B/"v201-instructions.csv")}
    assert len(refs)==2
    for name,(n,h) in instructions(exe,list(refs)).items():
        assert h==refs[name]==live[name] and n==2704
    for r,(_,_,pos,l,n,m) in zip(read(B/"v90-compute.csv"),SAMPLES_ORDER,strict=True):
        raw = (SAMPLES/f"{pos}-{l}-{n}-{m}.bin").read_bytes()
        assert digest(raw)==r["sample_sha256"] and len(raw)==m*n*34//32+256*4*(n+m)
    print("Verified both SM86 kernels and nine samples",exe,digest(exe.read_bytes()))


def disassemble(exe,names):
    data = subprocess.check_output(["cuobjdump","-sass","-fun",",".join(names),exe],text=True)
    out = {}
    for part in data.split("Function : ")[1:]:
        code = {int(pc,16):inst.strip() for pc,inst in
                re.findall(r"/\*([0-9a-f]+)\*/\s+([^;\n]+);",part)}
        assert code and min(code)==0
        out[part.split()[0]] = code
    assert set(out)==set(names)
    return out


def site(pc,inst):
    if pc<0x410:
        return "setup"
    if pc>=0x9760:
        return "scatter"
    if pc in START:
        return START[pc]
    op = inst.split()[0]
    if op.startswith("LDG"):
        return "input_load" if ".128" in op else "scale_load" if ".64" in op else "code_load"
    if op.startswith("I2F"):
        return "code_expand"
    if op.startswith("HADD2"):
        return "scale_expand"
    if op in ("FFMA","FMUL"):
        return op
    return "other"


def instances(m):
    ids = m.correlation_ids()
    data = {ids.as_uint64(i):m.as_uint64(i) for i in range(m.num_instances())}
    assert len(data)==m.num_instances() and sum(data.values())==m.value()
    return data


def collect(report,code,groups,peaks):
    import ncu_report as nr
    path = Path(f"profiles/v202-{report}.ncu-rep")
    ctx = nr.load_report(str(path))
    rg = ctx.range_by_idx(0)
    assert rg.num_actions()==9
    rows = []
    for i,(phase,key,token,l,n,m) in enumerate(SAMPLES_ORDER):
        a = rg.action_by_idx(i)
        name = a.name(nr.IAction.NameBase_MANGLED)
        assert f"ILi{n}E" in name
        assembly = code[name]
        def value(k):
            return a.metric_by_name(k).value()
        assert [value("launch__grid_dim_"+d) for d in "xyz"]==[4,16,m//64]
        assert value("launch__block_size")==128
        cols = dict(report=report,phase=phase,projection=key,token=token,layer=l,inputs=n,outputs=m)
        pc = "smsp__pcsamp_"
        stats = {k:int(value(pc+k)) for k in ("sample_count","buffer_overflow","dropped_bytes",
                                              "interval_cycles","aggregated_passes")}
        metrics = {k[len(pc+"warps_issue_stalled_"):-len("_not_issued")]:a.metric_by_name(k)
                   for k in a.metric_names() if k.startswith(pc+"warps_issue_stalled_")
                   and k.endswith("_not_issued")}
        ni = sum(metric.value() for metric in metrics.values())
        inst = instances(a.metric_by_name("inst_executed"))
        base = min(inst)
        assert sum(inst.values())==value("smsp__inst_executed.sum")
        assert a.sass_by_pc(base).strip().startswith("MOV")
        assert all(a.sass_by_pc(base+offset).strip().split()[0]==assembly[offset].split()[0] for offset in START)
        totals = defaultdict(Counter)
        for addr,count in inst.items():
            pos = addr-base
            totals[site(pos,assembly[pos])]["instructions"] += count
        for reason,metric in metrics.items():
            if not metric.value():
                continue
            for addr,count in instances(metric).items():
                if count:
                    pos = addr-base
                    category = site(pos,assembly[pos])
                    totals[category]["not_issued"] += count
                    totals[category][reason] += count
                    if reason=="long_scoreboard":
                        peaks[key,pos] += count
        for category,counts in sorted(totals.items()):
            groups.append(dict(**cols,site=category,**{k:counts[k] for k in ("instructions","not_issued",*REASONS)}))
        rows.append(dict(**cols,**stats,instructions=sum(inst.values()),not_issued=int(ni),
                         long_scoreboard=int(metrics["long_scoreboard"].value()),
                         active_pct=round(value("smsp__issue_active.avg.pct_of_peak_sustained_active"),4),
                         registers=int(value("launch__registers_per_thread"))))
    return rows


def export():
    verify()
    symbols = [r["symbol"] for r in read(B/"v90-instructions.csv")]
    code = disassemble(EXE,symbols)
    records,groups,hot = [],[],[]
    for report in REPORTS:
        peaks = Counter()
        records.extend(collect(report,code,groups,peaks))
        for key in ("gdn","qsa","out"):
            asm, = [asm for name,asm in code.items() if ("ILi4096E" in name)==(key=="out")]
            subset = [(pos,c) for (k,pos),c in peaks.most_common() if k==key]
            for pos,c in subset[:16]:
                hot.append(dict(report=report,projection=key,offset=hex(pos),instruction=asm[pos],
                                long_scoreboard=c))
    save(202,"captures",records)
    save(202,"sites",groups)
    save(202,"hot",hot)


def check():
    ref = read(B/"v90-compute.csv")
    records = iter(read(B/"v202-captures.csv"))
    groups = read(B/"v202-sites.csv")
    assert len(groups)==len({(r["report"],r["token"],r["projection"],r["site"]) for r in groups})
    for report in REPORTS:
        dropped = 0
        for r,(phase,key,pos,l,n,m) in zip(ref,SAMPLES_ORDER,strict=True):
            s = next(records)
            assert [s[k] for k in ("report","phase","projection","token","layer","inputs","outputs")]==[
                report,phase,key,str(pos),str(l),str(n),str(m)]
            assert s["instructions"]==r["inst"] and s["registers"]==r["registers"]
            assert 0<int(s["long_scoreboard"])<int(s["not_issued"])<int(s["sample_count"])
            dropped += int(s["dropped_bytes"])
            if report=="fixed":
                assert int(s["interval_cycles"])==1024 and int(s["buffer_overflow"])==0
            subset = [t for t in groups if t["report"]==report and t["phase"]==phase and t["projection"]==key]
            assert set(START.values())<={t["site"] for t in subset}
            for field in ("not_issued","long_scoreboard","instructions"):
                assert sum(int(t[field]) for t in subset)==int(s[field])
        if report=="fixed":
            assert dropped==0
        print(report,"dropped bytes",dropped)
        for key in ("gdn","out","qsa"):
            subset = [t for t in groups if t["report"]==report and t["projection"]==key]
            def total(k,sites=None):
                return sum(int(t[k]) for t in subset if sites is None or t["site"] in sites)
            ls = total("long_scoreboard")
            ni = total("not_issued")
            first = total("long_scoreboard",START.values())
            print(key,"first sites",first,"of",ls,"long scoreboard,",ni,"all not issued,",
                  round(100*first/ls,2),"% of long scoreboard,",round(100*first/ni,2),"% of nonissue")
            top = [r for r in read(B/"v202-hot.csv") if r["projection"]==key and r["report"]==report]
            assert len(top)==16 and sum(int(r["long_scoreboard"]) for r in top)<=ls
            for r in top:
                if int(r["offset"],16) in START:
                    assert total("long_scoreboard",[START[int(r["offset"],16)]])==int(r["long_scoreboard"])
    assert next(records,None) is None


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions and use optional export.")
    if sys.argv[1:]:
        export()
    check()
