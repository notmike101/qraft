"""Check three-tile gate scheduling, paired full strips and Nsight Compute replay."""
from pathlib import Path
from statistics import median
import sys

from compact81 import report, summary
from opening58 import B, digest, read
from order92 import FIELDS
import route109
from strip73 import STARTS
from tail118 import schedule
from tiles94 import save

PROBES = {
    119: (3, Path("build/triple119/triple_gate.exe"),
          "40cd8036839e47bad5a467ba0bba5e6050b4e8506e237a32f220651392f17e40"),
    120: (2, Path("build/relaxed120/relaxed_gate.exe"),
          "34dddaab9043c4f3badb9e9c3be45383ee495529370f3c2b5e89ffe2c1f32f01"),
}


def coverage():
    # Replay the actual offsets of regular tiles. Check coverage independently
    # for the gate and downstream consumers, including all short remainders.
    for n in range(1537):
        regular = list(range(0,n-4,8))
        gate,down = [],[]
        for offset in regular:
            if offset%32:
                continue
            left = n-offset
            width = 32 if left>=29 else 24 if left>=21 else 16 if left>=13 else 8
            gate.append((offset,width))
            for j in range(0,width,16):
                down.append((offset+j,min(16,width-j)))
        for plan in (gate,down):
            assert [x+i for x,w in plan for i in range(0,w,8)]==regular
        q,p,s,t,z,live = schedule(n)
        assert sum(w==24 for x,w in gate)==z
        assert sum(w==16 for x,w in down)==2*q+p
        assert sum(w==8 for x,w in down)==s
        assert sum(min(w,n-x) for x,w in gate if w==24)==live
        assert int(n>8*len(regular))==t


def kernels(bits,arm,blocks):
    parts = route109.kernels(bits,0)
    if arm:
        parts[2] = ("triple_gate::group",1,1,32)
        rows = 8 if bits==4 else 4
        def residual(r,w,b,u):
            return (f"void triple_gate::residual<{bits+8}, {r}, {w}, {b}, {u}>",256//r,256,128)
        parts[5:7] = [residual(4,24,blocks,1),residual(4,16,3,2 if bits==4 else 1),
                      residual(rows,8,16//rows,1)]
    return parts


def check_code(code,blocks):
    old = {r["symbol"]:r for r in read(B/"v117-instructions.csv")}
    shared = [r for r in code if r["symbol"] in old]
    assert len(shared)==30 and len({r["symbol"] for r in code})==len(code)==37
    assert all(old[r["symbol"]]==r for r in shared)
    new = [r for r in code if r["symbol"] not in old]
    assert all("triple_gate" in r["symbol"] and int(r["count"])>0 and len(r["sha256"])==64 for r in new)
    assert sum("5group" in r["symbol"] for r in new)==1
    for bits in (4,5):
        for width in (8,16,24):
            rows = 8 if bits==4 and width==8 else 4
            assert sum(f"8residualILi{bits+8}ELi{rows}ELi{width}E" in r["symbol"] for r in new)==1
    if blocks==2:
        original = read(B/"v119-instructions.csv")
        def unchanged(data):
            return [r for r in data if "4ELi24E" not in r["symbol"]]
        assert len(unchanged(code))==35 and unchanged(code)==unchanged(original)
    print("30 shared six-chunk kernels matched v117")


def pairs(data,version):
    return list(summary(data,(version,version+1),2,(*STARTS,-6,-7)))


def check_counters(data,design):
    expected = (r for bits in (4,5) for r in route109.launches(bits,design))
    for ref,r in zip(expected,data,strict=True):
        assert all(str(value)==r[key] for key,value in ref.items())
        assert int(r["elapsed_ns"])>0 and all(float(r[k])>=0 for k in FIELDS)
    for bits in (4,5):
        for arm in (0,1):
            subset = [r for r in data if int(r["gate"])==bits and int(r["arm"])==arm]
            selected = [r for r in subset if 5<=int(r["index"])<=6+arm]
            print(bits,arm,"whole strip, residual grids ms",
                  *(round(sum(int(r["elapsed_ns"]) for r in rows)/1e6,4) for rows in (subset,selected)))
            print("residual warp inst, DRAM read, local ld, st",
                  *(sum(int(r[k]) for r in selected) for k in ("inst","dram_read","local_ld","local_st")))
            if arm:
                triple = [r for r in subset if int(r["index"])==5]
                print("triples registers, occupancy",
                      *(median(float(r[k]) for r in triple) for k in ("registers","occupancy_pct")))


def check(version,blocks,design):
    coverage()
    check_code(read(B/f"v{version}-instructions.csv"),blocks)
    stats = pairs(read(B/f"v{version}-strip.csv"),version)
    assert [{k:str(x) for k,x in r.items()} for r in stats]==read(B/f"v{version}-summary.csv")
    report(stats,2)
    for seed in (version,version+1):
        for order in (0,1):
            group = [r["change_pct"] for r in stats if r["seed"]==seed and r["reverse"]==order]
            assert len(group)==40
            print(seed,order,"wins, median %",sum(t<0 for t in group),round(median(group),4))
    check_counters(read(B/f"v{version}-compute.csv"),design)


def run(version,export):
    blocks,exe,binary = PROBES[version]
    print("v",version,"launch bound",blocks)

    def design(bits,arm):
        return kernels(bits,arm,blocks)

    if export:
        assert digest(exe.read_bytes())==binary
        code = [{k:str(x) for k,x in r.items()} for r in route109.compare(exe)]
        check_code(code,blocks)
        data = list(route109.samples(version,binary))
        stats = pairs(data,version)
        profile = list(route109.counters(version,exe,binary,design))
        for name,rows in (("instructions",code),("strip",data),("summary",stats),("compute",profile)):
            save(version,name,rows)
    check(version,blocks,design)


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["119","export"],["120","export"]):
        raise SystemExit("Enable assertions. Optional: 119 export or 120 export with private artifacts.")
    if sys.argv[1:]:
        run(int(sys.argv[1]),True)
    else:
        for v in PROBES:
            run(v,False)
