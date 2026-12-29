"""Validate private review samples for exact index scoring and selection."""
import csv
import json
from pathlib import Path
import sys

from basalt70 import instructions
from issue90 import review_turns
from opening58 import B, digest, read
import selection93
import session89

EXE = Path("build/index98/capture_index.exe")
CAP = Path("profiles/v98-observe")
SAMPLES = Path("results/index98")
SHA = "693c7e69331ded40f9638dd97d69926624934e50bff9c53ba2b1a7fdd1bee73c"
CASES = [(p,l) for p in (38400,116736,190464) for l in (3,19,39)]
SCORER = "indexPanelILi16ELi2ELi2ELi0ELi1E"
SELECTOR = "parallelSelectILi512E"


def save(name,rows):
    with (B/f"v98-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def reference():
    return {r["symbol"]:r["sha256"] for r in read(B/"v89-instructions.csv")
            if SCORER in r["symbol"] or SELECTOR in r["symbol"]}


def scores(pos):
    return sum((pos+i+1)//4 for i in range(256))


def collect():
    assert CAP.with_suffix(".sha").read_text()==digest(EXE.read_bytes())==SHA
    assert json.loads(CAP.with_suffix(".args").read_bytes())==selection93.options(CAP)
    for ext in (".bin",".csv"):
        assert CAP.with_suffix(ext).read_bytes()==session89.BASE.with_suffix(ext).read_bytes()
    log = CAP.with_suffix(".log")
    lines = log.read_bytes().decode(errors="replace").splitlines()
    assert "pack_norm=1" in lines and "q6_blocks=1" not in lines
    samples = [r for r in lines if r.startswith("index token=")]
    assert sorted(samples)==sorted(f"index token={pos} layer={l}" for pos,l in CASES)
    save("turns",review_turns(log,lines))
    save("checks",[dict(item=key,sha256=digest(p.read_bytes()),size=p.stat().st_size) for key,p in
                   (("capture",EXE),("routes",CAP.with_suffix(".bin")),("draws",CAP.with_suffix(".csv")))])
    live = reference()
    actual = instructions(EXE,list(live))
    assert all(actual[k][1]==v for k,v in live.items())
    save("instructions",[dict(symbol=k,sha256=v) for k,v in live.items()])
    rows = []
    for pos,l in CASES:
        raw = (SAMPLES/f"{pos}-{l}.bin").read_bytes()
        offset = 256*512*4+(pos+256)//4*128*2
        ids = raw[offset:offset+256*512*4]
        assert ids==selection93.sample(pos,l).read_bytes()
        assert len(raw)==offset+len(ids)+scores(pos)*4
        rows.append(dict(token=pos,layer=l,sha256=digest(raw),ids_sha256=digest(ids),scores=scores(pos)))
    save("samples",rows)


def check():
    checks = read(B/"v98-checks.csv")
    assert checks[0]["item"]=="capture" and checks[0]["sha256"]==SHA
    assert checks[1:]==read(B/"v89-checks.csv")[1:]
    live = reference()
    assert len(live)==2
    for r in read(B/"v98-instructions.csv"):
        assert live.pop(r["symbol"])==r["sha256"]
    assert not live
    for t,r in zip(read(B/"v98-turns.csv"),read(B/"v93-turns.csv"),strict=True):
        assert all(t[k]==r[k] for k in r if k!="free") and int(t["free"])>=640*2**20
    index = {(int(r["token"]),int(r["layer"])):r["sha256"] for r in read(B/"v93-locality.csv")}
    for (pos,l),r in zip(CASES,read(B/"v98-samples.csv"),strict=True):
        assert (int(r["token"]),int(r["layer"]),int(r["scores"]))==(pos,l,scores(pos))
        assert len(r["sha256"])==64 and r["ids_sha256"]==index[pos,l]
    print("verified scores to replay",sum(scores(pos) for pos,l in CASES),"selected IDs",256*512*len(CASES))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["capture"]:
        selection93.capture(EXE,CAP,SHA,SAMPLES,len(CASES))
    else:
        if sys.argv[1:]==["export"]:
            collect()
        else:
            assert len(sys.argv)==1
        check()
