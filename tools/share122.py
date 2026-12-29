"""Audit the concurrent CPU shared gate and up probe using the private Systems replay."""
from contextlib import closing
from pathlib import Path
import json
import sqlite3
from statistics import mean, median
import sys

from basalt70 import instructions
from compact81 import report, summary
from opening58 import B, digest, read
import route109
from strip73 import STARTS, identity
from tiles94 import save

PROBES = {
    122: (Path("build/share122/shared_cpu.exe"),
          "1303a4d89cf9dfd31a406a98a065d5b7ef67daa936b409ccf09d26e9db4cbb46"),
    123: (Path("build/share123/shared_graph.exe"),
          "c859ab5708065490368c6d6aeafeaecb9c5bbeb59a896d5fc2c4fd63b85bc62b"),
}
CPU = (0,0,96,192)
PREFIX = ("_Z12zipPositionsILi4ELi2048ELi2048E","_Z12zippedPromptILi2048ELi4ELi4ELi16ELi4ELi3ELb0")


def code(version):
    exe,binary = PROBES[version]
    assert digest(exe.read_bytes())==binary
    yield from route109.compare(exe)
    names = [r["symbol"] for r in read(B/"v117-instructions.csv") if r["symbol"].startswith(PREFIX)]
    for name,(count,sha) in sorted(instructions(exe,names).items()):
        yield dict(symbol=name,count=count,sha256=sha)


def check_code(data):
    old = {r["symbol"]:r for r in read(B/"v121-instructions.csv")}
    assert len({r["symbol"] for r in data})==len(data)==39
    assert all(old[r["symbol"]]==r for r in data)
    assert sum(r["symbol"].startswith(PREFIX) for r in data)==2


def union(intervals):
    result = []
    for a,b in sorted(intervals):
        assert b>a
        if result and a<=result[-1][1]:
            result[-1] = (result[-1][0],max(b,result[-1][1]))
        else:
            result.append((a,b))
    return result


def duration(intervals):
    return sum(b-a for a,b in union(intervals))


def overlap(intervals,a,b):
    return sum(max(0,min(y,b)-max(x,a)) for x,y in intervals)


def capture(version,bits):
    _,binary = PROBES[version]
    base = Path(f"profiles/v{version}-share-{bits}")
    identity(base,binary)
    assert json.loads(base.with_suffix(".args").read_bytes())==[str(version),str(bits)]
    log = Path(f"results/v{version}-memcheck-{bits}.log").read_text(encoding="utf-8")
    assert "ERROR SUMMARY: 0 errors" in log
    for arm in range(4):
        assert f"{version},{2 if bits==4 else 25},{bits},{bits+1},130816,50331648,-1,{arm},{arm},0.000000" in log
    with closing(sqlite3.connect(base.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)) as db:
        kernels = db.execute("""SELECT k.start,k.end,s.value,k.gridX,k.gridY,k.gridZ,k.blockX,k.streamId
                              FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
                              ORDER BY k.start""").fetchall()
        clears = db.execute("SELECT start,end,bytes,streamId FROM CUPTI_ACTIVITY_KIND_MEMSET ORDER BY start").fetchall()
        moves = db.execute("SELECT start,end,bytes,copyKind,streamId FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start").fetchall()
        hosts = db.execute("SELECT start,end,streamId FROM CUPTI_ACTIVITY_KIND_GRAPH_HOST_NODE_AND_HOST_LAUNCH ORDER BY start").fetchall()
        assert len(kernels)==120 and len(clears)==8 and len(moves)==12 and len(hosts)==4
        for j,(a,b,size,stream) in enumerate(clears):
            arm,n = j//2,CPU[j//2]
            part = kernels[15*j:15*j+15]
            assert size==1024 and all(r[-1]==stream for r in part)
            assert [r[2] for r in part]==["distribute","scheduleTails","group","stageGate","gateGrid",
                "gateGrid","panelProjection","stageGate","panelProjection","project","project","matrixExpert",
                "zipPositions","zippedPrompt","zippedPrompt"]
            gpu = 1536-n
            assert [r[3:7] for r in part[-3:]]==[(8,gpu//4,1,256),(8,gpu//16,4,128),(8,gpu//16,4,128)]
            active = union([r[:2] for r in part])
            last = part[-1][1]
            fields = ("d2h_ns","host_ns","h2d_ns","copy_overlap_ns","host_overlap_ns","late_ns","compute_lead_ns","return_delay_ns")
            times = dict.fromkeys(fields,0)
            if n:
                k = j-4
                begin,end,side = hosts[k]
                first,u,v = moves[3*k:3*k+3]
                assert side!=stream and all(t[-1]==side for t in (first,u,v))
                assert first[2:4]==(n*2048*4,2) and u[2:4]==v[2:4]==(n*512*4,1)
                assert first[0]<first[1]<=begin<end<=u[0]<u[1]<=v[0]<v[1]
                assert u[0]>=part[8][1] and (j==7 or v[1]<=clears[j+1][0])
                copies = [t[:2] for t in (first,u,v)]
                times = dict(d2h_ns=first[1]-first[0],host_ns=end-begin,h2d_ns=duration(copies[1:]),
                             copy_overlap_ns=sum(overlap(active,*pair) for pair in copies),
                             host_overlap_ns=overlap(active,begin,end),late_ns=max(0,v[1]-last),
                             compute_lead_ns=last-end,return_delay_ns=u[0]-last)
                last = max(last,v[1])
                a = min(a,first[0])
            yield dict(gate=bits,arm=arm,window=j%2,cpu_rows=n,d2h_bytes=n*2048*4,h2d_bytes=n*1024*4,
                       span_ns=last-a,busy_ns=duration(active),route_ns=duration([r[:2] for r in part[:12]]),
                       shared_ns=duration([r[:2] for r in part[12:]]),**times)


def pairs(data,version):
    return list(summary(data,(version,version+1),4,(*STARTS,-6)))


def check(version):
    print('version',version)
    check_code(read(B/f"v{version}-instructions.csv"))
    samples = read(B/f"v{version}-strip.csv")
    stats = pairs(samples,version)
    for seed in (version,version+1):
        for arm in range(4):
            group = sorted(float(r["strip_ms"]) for r in samples if int(r["seed"])==seed
                           and int(r["arm"])==arm and int(r["start"])>=0)
            assert len(group)==400
            print(seed,arm,"mean, median, p95, p99, worst ms",
                  *(round(t,4) for t in (mean(group),median(group),group[379],group[395],max(group))))
    assert [{k:str(v) for k,v in r.items()} for r in stats]==read(B/f"v{version}-summary.csv")
    report(stats,4)
    for arm in range(1,4):
        selected = [r for r in stats if r["arm"]==arm]
        assert len(selected)==160
        print(arm,"wins",sum(r["change_pct"]<0 for r in selected),"seed/order %",*(
            round(median(r["change_pct"] for r in selected if r["seed"]==s and r["reverse"]==p),3)
            for s in (version,version+1) for p in (0,1)))
    records = [{k:int(x) for k,x in r.items()} for r in read(B/f"v{version}-overlap.csv")]
    assert len(records)==16
    for i,r in enumerate(records):
        assert (r["gate"],r["arm"],r["window"])==(4+i//8,i//2%4,i%2)
        n = CPU[r["arm"]]
        assert r["cpu_rows"]==n and r["d2h_bytes"]==n*8192 and r["h2d_bytes"]==n*4096
        assert 0<r["busy_ns"]<=r["span_ns"] and r["route_ns"]+r["shared_ns"]>=r["busy_ns"]
        assert 0<=r["host_overlap_ns"]<=r["host_ns"]
        assert 0<=r["copy_overlap_ns"]<=r["d2h_ns"]+r["h2d_ns"]
        assert (r["host_ns"]>0)==bool(n)
        if n:
            assert r["compute_lead_ns"]>0 and r["return_delay_ns"]>=-r["compute_lead_ns"]
            assert r["late_ns"]>=max(0,r["return_delay_ns"]+r["h2d_ns"])
    for arm in (2,3):
        data = [r for r in records if r["arm"]==arm]
        print(arm,"host ms, copy ms, copy outside kernels ms, late ms",
              round(sum(r["host_ns"] for r in data)/1e6,4),
              round(sum(r["d2h_ns"]+r["h2d_ns"] for r in data)/1e6,4),
              round(sum(r["d2h_ns"]+r["h2d_ns"]-r["copy_overlap_ns"] for r in data)/1e6,4),
              round(sum(r["late_ns"] for r in data)/1e6,4))


def export(version):
    exe,binary = PROBES[version]
    source = list(code(version))
    check_code([{k:str(v) for k,v in r.items()} for r in source])
    samples = list(route109.samples(version,binary))
    values = pairs(samples,version)
    records = [r for bits in (4,5) for r in capture(version,bits)]
    for name,data in (("instructions",source),("strip",samples),("summary",values),("overlap",records)):
        save(version,name,data)


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["122","export"],["123","export"]):
        raise SystemExit("Enable assertions. Optional: 122 export or 123 export with private artifacts.")
    if sys.argv[1:]:
        v = int(sys.argv[1])
        export(v)
        check(v)
    else:
        for v in PROBES:
            check(v)
