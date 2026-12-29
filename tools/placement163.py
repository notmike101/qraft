"""Check residual mixer block placement and tile width against the v161 control."""
from pathlib import Path
from statistics import median
import sys

from basalt70 import functions, instructions
from counters78 import METRICS
from mixer113 import counters, samples, paired
from opening58 import B, digest, read
from tiles94 import save

VERSION = (int(sys.argv[1]) if __name__=="__main__" and sys.argv[1:2] in (["164"],["175"]) else 163)
KERNEL = "placedDown" if VERSION==163 else "stripedDown"
EXE = Path("build/placed163/placed_mixer.exe")
BINARY = "53e48bd844a0104c80fe95f571750e2f85766dcc6a2b8212d389b28971a41809"
if VERSION==164:
    EXE = Path("build/stripe164/stripe_mixer.exe")
    BINARY = "7181a20b6a329abcaa33c1013dd6822553c44a907bb4c08c7c8278cdca0058fd"
if VERSION==175:
    KERNEL = "wideDown"
    EXE = Path("build/six173/wide_mixer.exe")
    BINARY = "1538338b514f95d380f08ead9d51d1fe4176f86719d7b7940333059a6458ff6c"
SEEDS = range(VERSION,VERSION+4)
WORDS = 8192+256+260+2048


def grids(batch):
    tiles = batch//8
    if VERSION==175:
        return ((1,tiles,17),(1,tiles//2,17),(1,tiles//2,17),(1,tiles,9))
    if VERSION==164:
        return ((1,tiles,17),)+((17*tiles,1,1),)*3
    groups = (tiles+3)//4
    return ((1,tiles,17),(tiles*16+groups,1,1),(groups,65,1),(65,groups,1))


def mapping(batch):
    tiles = batch//8
    for arm,(nx,ny,nz) in enumerate(grids(batch)):
        seen = set()
        if VERSION==175:
            rows = 8 if arm==3 else 4
            positions = 16 if arm in (1,2) else 8
            for z in range(nz):
                for y in range(ny):
                    for warp in range(4):
                        base = (z*4+warp)*rows
                        for token in range(y*positions,(y+1)*positions):
                            for col in range(base,min(base+rows,260)):
                                assert (token,col) not in seen
                                seen.add((token,col))
            assert seen=={(token,col) for token in range(batch) for col in range(260)}
            continue
        for z in range(nz):
            for y in range(ny):
                for x in range(nx):
                    for w in range(4):
                        if arm==0:
                            row,tile = z*4+w,y
                        elif VERSION==164:
                            width = (0,17,4,8)[arm]
                            rank = x%width+(x//(width*tiles))*width
                            tile = (x//width)%tiles
                            if width!=17 and x>=16*tiles:
                                rank,tile = 16,x-16*tiles
                            row = rank*4+w
                        elif arm==1:
                            row,tile = ((x//tiles*4+w,x%tiles) if x<tiles*16 else (64,(x-tiles*16)*4+w))
                        elif arm==2:
                            row,tile = y,x*4+w
                        else:
                            row,tile = x,y*4+w
                        if row<65 and tile<tiles:
                            assert (row,tile) not in seen
                            seen.add((row,tile))
        assert seen=={(r,t) for r in range(65) for t in range(tiles)}


def control():
    rows = read(B/"v161-instructions.csv")
    return {r["symbol"]:r for r in rows if r["symbol"].startswith(("_ZN11packed_norm10upCombined",
             "_ZN11packed_norm13downActivated","_ZN11packed_norm9normalizeILb0"))}


def isa():
    assert digest(EXE.read_bytes())==BINARY
    # The verifier also contains a different global wideDown<260>.
    tag = "packed_norm8wideDown" if VERSION==175 else KERNEL
    names = sorted(set(control())|{n for n in functions(EXE) if tag in n})
    for name,(count,sha) in sorted(instructions(EXE,names).items()):
        yield dict(symbol=name,count=count,sha256=sha)


def audit():
    rows = read(B/f"v{VERSION}-instructions.csv")
    known = control()
    assert len(known)==3 and len({r["symbol"] for r in rows})==len(rows)==(6 if VERSION==175 else 9)
    for r in rows:
        if r["symbol"] in known:
            assert r==known.pop(r["symbol"])
        else:
            assert KERNEL in r["symbol"] and int(r["count"])>0 and len(r["sha256"])==64
    assert not known
    if VERSION==175:
        tags = ("wideDownILi4ELi16ELi3E","wideDownILi4ELi16ELi4E","wideDownILi8ELi8ELi3E")
        assert all(sum(tag in r["symbol"] for r in rows)==1 for tag in tags)
    for b in (256,240):
        mapping(b)


def launches():
    for arm in range(4):
        for i,name in enumerate(("normalize",KERNEL if arm else "downActivated","upCombined")):
            yield arm,i,name


def check():
    audit()
    stats = list(paired(read(B/f"v{VERSION}-mixer.csv"),SEEDS,WORDS))
    assert [{k:str(v) for k,v in r.items()} for r in stats]==read(B/f"v{VERSION}-summary.csv")
    products = [r for r in read(B/"v162-products.csv") if (r["inputs"],r["outputs"])==("8192","260")]
    assert sum(int(r["calls"]) for r in products)==60080
    print("Review down kernel summed seconds",sum(int(r["elapsed_ns"]) for r in products)/1e9)
    for b in (256,240):
        for arm in (1,2,3):
            group = [r for r in stats if r["arm"]==arm and r["batch"]==b]
            changes = [r["change_pct"] for r in group]
            assert len(changes)==8
            print(b,arm,"wins",sum(p<0 for p in changes),"min/median/max",
                  *(round(f(changes),3) for f in (min,median,max)),"order medians",
                  *(round(median(r["change_pct"] for r in group if r["reverse"]==o),3) for o in (0,1)))
    for (arm,i,name),r in zip(launches(),read(B/f"v{VERSION}-compute.csv"),strict=True):
        assert (arm,i,name)==(int(r["arm"]),int(r["index"]),r["kernel"])
        assert int(r["elapsed_ns"])>0 and all(float(r[k])>=0 for k in METRICS)
        if i==1:
            assert r["grid"]==str(grids(256)[arm]) and r["block"]=="(128, 1, 1)"
            print(arm,"down ns, inst, registers, local loads, DRAM read, L2 read, issue, long scoreboard",
                  *(r[k] for k in ("elapsed_ns","inst","registers","local_ld","dram_read",
                                     "l2_read","issue_pct","long_scoreboard_pct")))


if __name__=="__main__":
    args = sys.argv[2:] if VERSION!=163 else sys.argv[1:]
    if not __debug__ or args not in ([],["isa"],["export"]):
        raise SystemExit("Run with assertions. Optionally choose 164 or 175 first. isa or export requires private artifacts.")
    if args:
        save(VERSION,"instructions",list(isa()))
        audit()
        if args==["isa"]:
            print("All three shared kernels match v161. Warp ownership verified.")
            raise SystemExit
        if VERSION==175:
            assert "ERROR SUMMARY: 0 errors" in Path("results/v175-memcheck.log").read_text()
        data = list(samples(SEEDS,VERSION,BINARY))
        save(VERSION,"mixer",data)
        save(VERSION,"summary",list(paired(data,SEEDS,WORDS)))
        save(VERSION,"compute",list(counters(VERSION,BINARY,launches)))
    check()
