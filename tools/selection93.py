"""Measure sparse block reuse on private v89 review inputs. Publish aggregates only."""
import csv
import json
from pathlib import Path
import subprocess
import sys

from basalt70 import instructions
from issue90 import review_turns
from opening58 import B, digest, read
from session59 import idle
import session89

EXE = Path("build/selection93/capture_selection.exe")
SAMPLES = Path("results/selection93")
CAP = Path("profiles/v93-observe")
CAP_SHA = "b4c3d222ad68c0c5f70ab13293169c37bebca14753bfaf6219cde647d659787e"
SWEEPS = ((0,(12,150,300)),(79872,(12,144,270)),(153600,(6,84,144)))
POSITIONS = [base+256*j for base,indices in SWEEPS for j in indices]
LAYERS = range(3,40,4)


def options(cap=CAP):
    args = session89.options()
    assert args==json.loads(session89.BASE.with_suffix(".args").read_bytes())
    return [arg.replace(str(session89.BASE),str(cap)) for arg in args]


def capture(exe=EXE,cap=CAP,sha=CAP_SHA,samples=SAMPLES,count=90):
    assert not list(cap.parent.glob(cap.name+".*"))
    assert digest(exe.read_bytes())==sha
    args = options(cap)
    idle()
    samples.mkdir()
    cap.with_suffix(".args").write_text(json.dumps(args))
    cap.with_suffix(".sha").write_text(digest(exe.read_bytes()))
    with cap.with_suffix(".log").open("xb") as out:
        subprocess.run([exe,*args],input=b"next\n"*3,stdout=out,stderr=subprocess.STDOUT,check=True)
    for ext in (".bin",".csv"):
        assert cap.with_suffix(ext).read_bytes()==session89.BASE.with_suffix(ext).read_bytes()
    assert len(list(samples.glob("*.bin")))==count


def save(name,rows):
    with (B/f"v93-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect():
    assert CAP.with_suffix(".sha").read_text()==digest(EXE.read_bytes())==CAP_SHA
    assert json.loads(CAP.with_suffix(".args").read_bytes())==options()
    for ext in (".bin",".csv"):
        assert CAP.with_suffix(ext).read_bytes()==session89.BASE.with_suffix(ext).read_bytes()
    log = CAP.with_suffix(".log")
    lines = log.read_bytes().decode(errors="replace").splitlines()
    assert "pack_norm=1" in lines and "q6_blocks=1" not in lines
    samples = [r for r in lines if r.startswith("selection token=")]
    assert sorted(samples)==sorted(f"selection token={pos} layer={l}" for pos in POSITIONS for l in LAYERS)
    save("turns",review_turns(log,lines))
    save("checks",[dict(item=key,sha256=digest(p.read_bytes()),size=p.stat().st_size) for key,p in
                   (("capture",EXE),("routes",CAP.with_suffix(".bin")),("draws",CAP.with_suffix(".csv")))])
    live = {r["symbol"]:r["sha256"] for r in read(B/"v89-instructions.csv")
            if "attendTileILi4ELb0ELi16ELi1E" in r["symbol"] or "parallelSelectILi512E" in r["symbol"]}
    assert len(live)==2
    actual = instructions(EXE,list(live))
    assert all(actual[k][1]==v for k,v in live.items())
    save("instructions",[dict(symbol=k,sha256=v) for k,v in live.items()])


def sample(pos,layer):
    return SAMPLES/f"{pos}-{layer}.bin"


def locality():
    import numpy as np
    for pos in POSITIONS:
        for l in LAYERS:
            raw = sample(pos,l).read_bytes()
            ids = np.frombuffer(raw,dtype="<i4").reshape(256,512)
            assert np.all(ids>=0) and np.all(ids<(pos+1+np.arange(256)[:,None])//4)
            assert np.all(np.diff(np.sort(ids),axis=1)>0)
            ordered = int((np.diff(ids,axis=1)>0).all(axis=1).sum())
            for width in (2,4,8):
                for stride in (1,256//width):
                    groups = ids.reshape(-1,width,512) if stride==1 else ids.reshape(width,-1,512).transpose(1,0,2)
                    def repeated(splits):
                        # Sort only for counting. Never reorder the attention operands.
                        v = groups.reshape(-1,width,32//splits,splits*16).transpose(0,2,1,3)
                        flat = v.reshape(-1,width*splits*16)
                        sorted_ids = np.sort(flat)
                        diff = np.diff(sorted_ids,axis=1)
                        hits = int((diff==0).sum())
                        # IDs occur at most once per row. A run of width
                        # equal values therefore includes all queries.
                        common = int((sorted_ids[:,width-1:]==sorted_ids[:,:1-width]).sum())
                        return hits,common
                    row = dict(token=pos,layer=l,sha256=digest(raw),sorted_queries=ordered,
                               width=width,stride=stride,requests=ids.size)
                    for splits in (1,4,16,32):
                        row[f"hits_{splits}"],row[f"common_{splits}"] = repeated(splits)
                    yield row


def check():
    checks = read(B/"v93-checks.csv")
    assert checks[0]["item"]=="capture" and checks[0]["sha256"]==CAP_SHA
    assert checks[1:]==read(B/"v89-checks.csv")[1:]
    kernels = {r["symbol"]:r["sha256"] for r in read(B/"v89-instructions.csv")
               if "attendTileILi4ELb0ELi16ELi1E" in r["symbol"] or "parallelSelectILi512E" in r["symbol"]}
    for r in read(B/"v93-instructions.csv"):
        assert kernels.pop(r["symbol"])==r["sha256"]
    assert not kernels
    ref = read(B/"v90-turns.csv")
    assert len(ref)==4
    for t,r in zip(read(B/"v93-turns.csv"),ref,strict=True):
        assert all(t[k]==r[k] for k in r if k!="free") and int(t["free"])>=640*2**20
    data = read(B/"v93-locality.csv")
    rows = iter(data)
    hashes = set()
    for pos in POSITIONS:
        for l in LAYERS:
            sha = None
            for width in (2,4,8):
                for stride in (1,256//width):
                    r = next(rows)
                    assert [int(r[k]) for k in ("token","layer","width","stride","requests")]==[
                        pos,l,width,stride,256*512]
                    assert int(r["sorted_queries"])==256
                    if sha is None:
                        sha = r["sha256"]
                        assert len(sha)==64 and sha not in hashes
                        hashes.add(sha)
                    assert sha==r["sha256"]
                    prev = shared = 0
                    for splits in (1,4,16,32):
                        hits,common = int(r[f"hits_{splits}"]),int(r[f"common_{splits}"])
                        assert prev<=hits<=256*512*(width-1)//width
                        assert shared<=common<=hits//(width-1)
                        if width==2:
                            assert common==hits
                        prev,shared = hits,common
    assert next(rows,None) is None
    for pos in POSITIONS:
        for width in (2,4,8):
            for stride in (1,256//width):
                group = [r for r in data if (int(r["token"]),int(r["width"]),int(r["stride"]))==(pos,width,stride)]
                print(pos,width,stride,*(round(100*sum(int(r[f"hits_{s}"]) for r in group)/(10*256*512),2)
                                         for s in (1,4,16,32)))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["capture"]:
        capture()
    else:
        if sys.argv[1:]==["export"]:
            collect()
            save("locality",list(locality()))
        else:
            assert len(sys.argv)==1
        check()
