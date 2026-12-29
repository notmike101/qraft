"""Audit immediate activation loads and joint warp scale sharing in the 32-route gate."""
from collections import Counter
from pathlib import Path
import re
from statistics import mean, median
import subprocess
import sys

from compact81 import report, summary
from opening58 import B, digest, read
from order92 import FIELDS
import route109
from strip73 import STARTS
from tiles94 import save


PROBES = {
    124: (Path("build/live124/live_gate.exe"), "immediate",
          "39ae983d17932490826068151782be0ba20f080a2d95860d3a17729261ea70e7"),
    125: (Path("build/live125/bound_gate.exe"), "coefficients",
          "95cd3bb950edb69095d8c8ad13524f7ed3a09bce3951bd4926293e216ee46555"),
}


def gates(rows,variant):
    control = {r["symbol"]:r for r in read(B/"v121-instructions.csv")}
    assert len(rows)==len({r["symbol"] for r in rows})==39
    shared = [r for r in rows if r["symbol"] in control]
    assert len(shared)==37 and all(control[r["symbol"]]==r for r in shared)
    names = {}
    for bits in (4,5):
        for arm,pattern in enumerate((f"gateGridILi{bits+8}ELi4ELi32ELi2ELi1E",
                                      f"live_gate{len(variant)}{variant}ILi{bits+8}E")):
            r, = [r for r in rows if pattern in r["symbol"]]
            assert (r["symbol"] in control)==(arm==0)
            assert int(r["count"])>0 and re.fullmatch("[0-9a-f]{64}",r["sha256"])
            names[r["symbol"]] = bits,arm
    return names


def intervals(text):
    # One unrolled 256-column step, bounded by the first backward branch.
    # All 64 float4 panel loads share one base. Each of the four channels
    # multiplies a component once, so the fourth FFMA is its final use.
    ops = re.findall(r"/\*([0-9a-f]+)\*/\s+(.*?)\s*;",text)
    end = next(i for i,(addr,op) in enumerate(ops)
               if op.startswith("BRA ") and int(op.split()[1],16)<int(addr,16))
    loop = ops[int(ops[end][1].split()[1],16)//16:end]
    loads = {}
    for i,(_,op) in enumerate(loop):
        m = re.fullmatch(r"LDG\.E\.128 R(\d+), \[R(\d+)\.64(?:\+(0x\w+))?\]",op)
        if m:
            loads[i] = int(m[1]),m[2],int(m[3] or "0",16)
    base,count = Counter(b for r,b,d in loads.values()).most_common(1)[0]
    assert count==64
    live = {}
    for i,(_,op) in enumerate(loop):
        if i in loads:
            r,b,d = loads[i]
            if b==base:
                for c in range(4):
                    assert r+c not in live
                    live[r+c] = (d,c,i,[])
        if op.startswith("FFMA "):
            regs = re.findall(r"\bR(\d+)",op)
            assert len(regs)==4
            for index in map(int,regs[1:3]):
                if index in live:
                    d,c,start,uses = live[index]
                    uses.append(i)
                    if len(uses)==4:
                        del live[index]
                        yield dict(offset=d,component=c,load=start,first=uses[0],last=i,loop=len(loop))
    assert not live


def schedule(exe,names):
    data = subprocess.check_output(["cuobjdump","-sass","-fun",",".join(names),exe],text=True)
    rows = []
    for part in data.split("Function : ")[1:]:
        bits,arm = names[part.split()[0]]
        rows.extend(dict(gate=bits,arm=arm,**r) for r in intervals(part))
    return sorted(rows,key=lambda r:(r["gate"],r["arm"],r["load"],r["component"]))


def check_schedule(data):
    assert len(data)==1024
    for bits in (4,5):
        for arm in (0,1):
            rows = [r for r in data if (r["gate"],r["arm"])==(bits,arm)]
            n, = {r["loop"] for r in rows}
            assert len(rows)==256 and {(r["offset"],r["component"]) for r in rows}=={
                (p*32768+j*512,c) for p in range(8) for j in range(8) for c in range(4)}
            delta = [0]*n
            for r in rows:
                assert 0<=r["load"]<r["first"]<r["last"]<n
                delta[r["load"]]+=1
                delta[r["last"]]-=1
            live = []
            active = 0
            for change in delta:
                active += change
                live.append(active)
            assert active==0 and min(live)>=0
            print(bits,arm,"loop instructions, peak/mean live, mean distance to first use",
                  n,max(live),round(mean(live),2),round(mean(r["first"]-r["load"] for r in rows),2))


def check(version,export):
    exe,variant,binary = PROBES[version]

    def design(bits,arm):
        parts = route109.kernels(bits,0)
        if arm:
            parts[4] = (f"void live_gate::{variant}<{bits+8}>",64,408,128)
        return parts

    def pairs(data):
        return list(summary(data,(version,version+1),2,(*STARTS,-6)))

    if export:
        assert digest(exe.read_bytes())==binary
        code = [{k:str(v) for k,v in r.items()} for r in route109.compare(exe)]
        live = schedule(exe,gates(code,variant))
        check_schedule(live)
        samples = list(route109.samples(version,binary))
        counters = list(route109.counters(version,exe,binary,design))
        for key,items in (("instructions",code),("lifetimes",live),("strip",samples),
                          ("summary",pairs(samples)),("compute",counters)):
            save(version,key,items)

    print(version,variant)
    gates(read(B/f"v{version}-instructions.csv"),variant)
    check_schedule([{k:int(v) for k,v in r.items()} for r in read(B/f"v{version}-lifetimes.csv")])
    counters = read(B/f"v{version}-compute.csv")
    expected = (r for bits in (4,5) for r in route109.launches(bits,design))
    for ref,r in zip(expected,counters,strict=True):
        assert all(str(value)==r[key] for key,value in ref.items())
        assert int(r["elapsed_ns"])>0 and all(float(r[k])>=0 for k in FIELDS)
    for bits in (4,5):
        for arm in (0,1):
            gate = [r for r in counters if (int(r["gate"]),int(r["arm"]),int(r["index"]))==(bits,arm,4)]
            print(bits,arm,"main gate us, registers, occupancy, issue, long scoreboard, local ld/st, warp inst",
                  round(sum(float(r["elapsed_ns"]) for r in gate)/1000,3),
                  *(round(mean(float(r[k]) for r in gate),3) for k in
                    ("registers","occupancy_pct","issue_pct","long_scoreboard_pct")),
                  *(sum(int(r[k]) for r in gate) for k in ("local_ld","local_st","inst")))
    samples = read(B/f"v{version}-strip.csv")
    stats = pairs(samples)
    assert [{k:str(v) for k,v in r.items()} for r in stats]==read(B/f"v{version}-summary.csv")
    report(stats,2)
    for seed in (version,version+1):
        for arm in (0,1):
            group = sorted(float(r["strip_ms"]) for r in samples if int(r["seed"])==seed
                           and int(r["arm"])==arm and int(r["start"])>=0)
            assert len(group)==400
            print(seed,arm,"mean, p95, p99, worst ms",*(round(t,4) for t in
                  (mean(group),group[379],group[395],max(group))))
        for order in (0,1):
            group = [r["change_pct"] for r in stats if r["seed"]==seed and r["reverse"]==order]
            assert len(group)==40
            print(seed,order,"wins, median %",sum(t<0 for t in group),round(median(group),4))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["124","export"],["125","export"]):
        raise SystemExit("Enable assertions. Optional: 124 export or 125 export with private artifacts.")
    if sys.argv[1:]:
        check(int(sys.argv[1]),True)
    else:
        for v in PROBES:
            check(v,False)
