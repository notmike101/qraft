"""Find shared expert work in the eight-chunk review windows only."""
from pathlib import Path
import sys
from opening58 import B, read
from tiles94 import save
from timeline71 import compute

# A triple is the kernel prefix, the grid dimensions, and launches per window.
# Six-chunk and single-chunk paths have different grids.
STAGES = {
    "scalar":("void gemv<0>",(1,2048,1),1),
    "input":("void zipPositions<4, 2048, 2048>",(8,512,1),1),
    "pair":("void zippedPrompt<2048, 4, 4, 16, 4, 3, 0, 128, 0>",(8,128,4),2),
    "activation":("swiglu(",(4096,1,1),1),
    "pack":("void zipPositions<4, 512, 512>",(2,512,1),1),
    "down":("void zippedPrompt<512, 4, 4, 16, 4, 3, 0, 128, 1>",(4,128,32),1),
    "weighted":("weighted(",(8,2048,1),1),
}


def family(symbol,x,y,z):
    name = symbol.replace("(int)","").replace("(bool)","")
    for tag,(prefix,grid,_) in STAGES.items():
        if (x,y,z)==grid and name.startswith(prefix):
            return tag
    return "other"


def trace(root=Path("profiles")):
    files = {v:root/f"v{v}-session" for v in (147,179)}
    return [r for r in compute(files,family,by_grid=True) if r["family"] in STAGES]


def check():
    data = read(B/"v190-review.csv")
    assert len(data)==2*3*len(STAGES)
    for version in (147,179):
        shapes = read(B/f"v{version}-shapes.csv")
        for stage,(_,grid,freq) in STAGES.items():
            records = [r for r in data if int(r["version"])==version and r["family"]==stage]
            total = 0
            for sweep,r in zip(read(B/f"v{version}-sweeps.csv"),records,strict=True):
                assert sweep["start_token"]==r["start_token"]
                windows = int(sweep["chunks"])//8*38
                assert int(r["calls"])==windows*freq,(version,stage,r["calls"],windows)
                assert int(r["summed_ns"])>=int(r["wall_ns"])==int(r["alone_ns"])+int(r["with_copy_ns"])
                assert 0<=int(r["with_h2d_ns"])<=int(r["with_copy_ns"])
                if stage in ("pair","down"):
                    ref, = [s for s in shapes if s["start_token"]==r["start_token"] and
                            s["kernel"]=="zippedPrompt" and tuple(int(s[k]) for k in ("grid_x","grid_y","grid_z"))==grid]
                    assert ref["elapsed_ns"]==r["summed_ns"] and ref["calls"]==r["calls"]
                total += windows
            assert total==3534
            print(version,stage,"summed, alone, with transfer s",
                  *(round(sum(int(r[k]) for r in records)/1e9,6) for k in ("summed_ns","alone_ns","with_copy_ns")))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Use assertions. Export needs both original review traces.")
    if sys.argv[1:]:
        save(190,"review",trace())
    check()
