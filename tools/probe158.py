"""Profile the verified v147 input kernels at real occupied context on standalone tensors."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

from basalt70 import instructions
from capture158 import EXE, LAYERS, ROOT, SHA, cases
from issue90 import FIELDS
from opening58 import B, digest, read
from tiles94 import save

REPLAY = Path("build/narrow158/replay_narrow.exe")
HASH = "276dbe8c255f0339ba341c96179786058e46f313a240e20448199bbeba8bd9e6"
BASE = Path("profiles/v158-narrow-0")
CONFIG = {
    (1,False): ("narrowInput<1, 2, 4, 1, 1, 0>",1544,128),
    (1,True): ("subwarpInput<1, 1, 4, 2, 1, 0>",576,128),
    (2,False): ("jointPanel<2, 2, 2, 0, 1>",1544,128),
    (2,True): ("jointPanel<2, 2, 2, 1, 0>",2304,64),
}


def check_samples():
    for case,row in zip(cases(),read(B/"v158-samples.csv"),strict=True):
        path = ROOT/("-".join(map(str,case))+".bin")
        assert digest(path.read_bytes())==row["sha256"]


def check_isa():
    filters = ("jointPanelILi2ELi2ELi2","narrowInputILi1ELi2ELi4","subwarpInputILb1ELi1ELi4ELi2")
    ref = {r["symbol"]:r["sha256"] for r in read(B/"v147-instructions.csv")
           if any(k in r["symbol"] for k in filters)}
    assert len(ref)==4
    return ref


def exact(arm=0):
    return [f"{t},{w},{l},{arm},{w*(9216 if l%4==3 else 12352)}"
            for l in LAYERS for t in range(4) for w in (1,2)]


def export():
    check_samples()
    assert digest(REPLAY.read_bytes())==HASH and digest(EXE.read_bytes())==SHA
    assert json.loads(BASE.with_suffix(".hash").read_bytes())["Hash"].lower()==HASH
    assert BASE.with_suffix(".exact").read_text().splitlines()==exact()
    ref = check_isa()
    cap = instructions(EXE,ref)
    probe = instructions(REPLAY,ref)
    save(158,"instructions",[dict(symbol=k,reference=v,capture=cap[k][1],replay=probe[k][1])
                             for k,v in ref.items()])
    units,*raw = read(Path(str(BASE)+"-raw.csv"))
    assert units[FIELDS["elapsed_ns"]]=="ns" and len({r["Process ID"] for r in raw})==1
    rows = []
    for (l,w),r in zip(((l,w) for l in LAYERS for w in (1,2)),raw,strict=True):
        name,grid,block = CONFIG[w,l%4==3]
        assert r["CC"]=="8.6" and r["Process Name"]==REPLAY.name
        assert name in r["Kernel Name"],r["Kernel Name"]
        assert r["Grid Size"]==str((grid,1,1)) and r["Block Size"]==str((block,1,1))
        rows.append(dict(turn=0,layer=l,width=w,kernel=name,**{k:r[v].replace(",","") for k,v in FIELDS.items()}))
    save(158,"compute",rows)


def check():
    ref = check_isa()
    for r in read(B/"v158-instructions.csv"):
        assert r["reference"]==ref.pop(r["symbol"])==r["capture"]==r["replay"]
    assert not ref
    groups = defaultdict(list)
    for (l,w),r in zip(((l,w) for l in LAYERS for w in (1,2)),read(B/"v158-compute.csv"),strict=True):
        key = w,l%4==3
        assert (int(r["turn"]),int(r["layer"]),int(r["width"]),r["kernel"])==(0,l,w,CONFIG[key][0])
        assert all(float(r[k])>=0 for k in FIELDS)
        assert int(r["local_ld"])==int(r["local_st"])==0
        groups[key].append(r)
    print("Width, QSA, logical weight MB, L1 request / L2 read / DRAM read MB, us, GB/s, DRAM %, issue %, long %, regs")
    for (w,qsa),rows in groups.items():
        def mid(k):
            return median(float(r[k]) for r in rows)
        size = (9216 if qsa else 12352)*2176
        print(w,qsa,*(round(v,3) for v in (size/1e6,mid("global_ld")*32/1e6,mid("l2_read")*32/1e6,
              mid("dram_read")/1e6,mid("elapsed_ns")/1e3,size/mid("elapsed_ns"),mid("dram_pct"),
              mid("issue_pct"),mid("long_scoreboard_pct"),mid("registers"))))
    for version in (147,154):
        for r in read(B/f"v{version}-verification.csv"):
            if r["kernel"] in ("narrowInput","subwarpInput","jointPanel") and int(r["width"])<3:
                w = int(r["width"])
                payload = {"jointPanel":30*12352+10*9216,"narrowInput":30*12352,"subwarpInput":10*9216}
                weight = payload[r["kernel"]]*2176*(944 if w==1 else 889)
                print(version,w,r["kernel"],"logical GB/s",round(weight/int(r["kernel_ns"]),2),
                      "exclusive seconds",round(int(r["exclusive_ns"])/1e9,6))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export requires original executables and NCU files.")
    if sys.argv[1:]:
        export()
    check()
