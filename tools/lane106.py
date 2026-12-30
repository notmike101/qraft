"""Validate logical Q/K packing, replay balance and generated loads."""
from pathlib import Path
from statistics import median
import sys

from basalt70 import functions, instructions
from opening58 import B, read, digest
from order92 import FIELDS
from reuse97 import raw
from taps104 import CASES, samples, summary
from tiles94 import save

EXE = Path("build/lane106/lane_delta.exe")
BINARY = "bef303d71535c97a3290153cc4974c39b9ad22b5b29ee6708e4a6f4257b815ef"
SYMBOLS = ("prepareJournal","gatedILb0E","deltaGroupILi16ELi2ELi4E")
ARMS = (1,2,3,5,6,7)


def check_layout():
    for w in (2,4):
        slots = [(l//(16*w))*(16*w)+(l%16)*w+(l//16)%w for l in range(128)]
        assert sorted(slots)==list(range(128))
        for pos in range(128):
            original = pos//(16*w)*(16*w)+(pos%w)*16+pos//w%16
            assert slots[original]==pos
        for lane in range(16):
            for j in range(4):
                for part in range(2):
                    c = j*2+part
                    assert slots[lane+part*16+j*32]==(c//w*16+lane)*w+c%w
    assert sorted((h*256+t)*128 for t in range(256) for h in range(32))==list(range(0,256*4096,128))


def fingerprints(exe=EXE):
    names = [name for name in functions(exe) if any(k in name for k in SYMBOLS)
             or name.startswith(("_ZN11delta_eight","_ZN10lane_delta","_ZN9recurrent10deltaGroupILi16ELi2E"))]
    for key,(n,sha) in sorted(instructions(exe,sorted(names)).items()):
        yield dict(symbol=key,count=n,sha256=sha)


def reader_threads(version,arm):
    if version==217:
        return 64 if arm else 128
    return (128,32,64,256)[arm%4] if version==216 else 128


def kernels(version):
    # (vector width, shared transpose, head-major storage, time unroll)
    designs = {
        106: [(1,0,0,4),(2,0,0,4),(4,0,0,4),(4,1,0,4),(1,0,0,4),(4,1,1,4),(4,1,0,2),(4,1,0,8)],
        107: [(1,0,0,4),(1,0,0,8),(1,0,0,16),(4,1,0,8),(1,0,0,4),(4,0,0,8),(4,1,0,16),(4,1,0,32)],
        216: [(1,0,0,4)]*4+[(4,0,0,8)]*4,
        217: [(1,0,0,4)]+[(4,0,0,u) for u in (8,8,8,8,4,2,1)]
    }
    for t,l in CASES:
        for arm,(w,shared,major,u) in enumerate(designs[version]):
            if w>1:
                names = (f"void lane_delta::producer<{w}, {shared}, {major}>",
                         f"void lane_delta::reader<{w}, {major}, {u}>")
            else:
                names = ("prepareJournal",f"void recurrent::deltaGroup<16, 2, {u}>")
            threads = reader_threads(version,arm)
            size = 32768
            if version==217 and arm in (2,3,5,6,7):
                rows = 2 if arm==3 else 1
                names = (names[0],f"void delta_eight::step<{rows}, {u}>")
                size //= rows
            grids = ((64,256,1),(size//threads,1,1),(8192,1,1))
            for i,(name,grid) in enumerate(zip((*names,"void gated<0>"),grids,strict=True)):
                yield t,l,arm,i,name,grid


def counters(version,exe,binary):
    rows = raw(exe,binary,Path(f"profiles/v{version}-step"),"profile")
    for (t,l,arm,i,name,grid),r in zip(kernels(version),rows,strict=True):
        assert name==r["kernel"],r["kernel"]
        yield dict(token=t,layer=l,arm=arm,stage=i,**r)


def check(version=106):
    check_layout()
    rows = list(summary(read(B/f"v{version}-step.csv"),version))
    assert [{k:str(x) for k,x in r.items()} for r in rows]==read(B/f"v{version}-summary.csv")
    prior = {r["symbol"]:r for r in read(B/"v105-instructions.csv") if any(k in r["symbol"] for k in SYMBOLS)}
    assert len(prior)==3
    if version==107:
        previous = {r["symbol"]:r for r in read(B/"v106-instructions.csv")}
        for name,r in previous.items():
            if name.startswith(("_ZN10lane_delta8producerILi4ELb0ELb0E", "_ZN10lane_delta8producerILi4ELb1ELb0E")) or "readerILi4ELb0ELi8E" in name:
                prior[name] = r
        assert len(prior)==6
    if version in (216,217):
        for r in read(B/"v107-instructions.csv"):
            if "readerILi4ELb0ELi8E" in r["symbol"] or "producerILi4ELb0ELb0E" in r["symbol"]:
                prior[r["symbol"]] = r
        assert len(prior)==5
    new = set()
    for r in read(B/f"v{version}-instructions.csv"):
        name = r["symbol"]
        if name in prior:
            assert prior.pop(name)==r
        else:
            if version==217:
                assert name.startswith("_ZN11delta_eight4step")
            else:
                assert name.startswith(("_ZN10lane_delta","_ZN9recurrent10deltaGroupILi16ELi2E"))
            assert int(r["count"])>0 and len(r["sha256"])==64
            new.add(name)
    assert not prior and len(new)=={106:9,107:4,216:0,217:5}[version]
    compute = read(B/f"v{version}-compute.csv")
    for (t,l,arm,i,name,grid),r in zip(kernels(version),compute,strict=True):
        assert (t,l,arm,i)==tuple(int(r[k]) for k in ("token","layer","arm","stage"))
        threads = reader_threads(version,arm) if i==1 else 128
        assert name==r["kernel"] and r["grid"]==str(grid) and r["block"]==str((threads,1,1))
        assert int(r["elapsed_ns"])>0 and all(float(r[k])>=0 for k in FIELDS)
    for arm in ARMS:
        group = [r for r in rows if r["arm"]==arm]
        change = [r["change_pct"] for r in group]
        assert len(change)==6
        print(arm,"wins",sum(x<0 for x in change),"min median max",
              *(round(f(change),3) for f in (min,median,max)),"order",
              *(round(median(r[f] for r in group),3) for f in ("first_control_pct","first_test_pct")),
              "median saved us",round(median(r["control_us"]-r["candidate_us"] for r in group),3))
    for arm in range(8):
        group = [r for r in compute if int(r["arm"])==arm]
        print(arm,"p/r/g us",*(median(int(r["elapsed_ns"]) for r in group[i::3])/1e3 for i in range(3)),
              "reader registers, load sectors, instructions",*(median(int(r[k]) for r in group[1::3])
                                                            for k in ("registers","global_ld","inst")))


def main(version,exe,binary):
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        assert digest(exe.read_bytes())==binary
        data = list(samples(version,exe,binary))
        stats = list(summary(data,version))
        save(version,"step",data)
        save(version,"summary",stats)
        save(version,"compute",list(counters(version,exe,binary)))
        save(version,"instructions",list(fingerprints(exe)))
    else:
        assert len(sys.argv)==1
    check(version)


if __name__=="__main__":
    main(106,EXE,BINARY)
