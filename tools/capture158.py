"""Real GDN and QSA projection inputs and exact outputs from a standalone v147 review."""
import json
from pathlib import Path
import subprocess
import sys

from issue90 import review_turns
from opening58 import B, digest, read
from session59 import idle
import session147
from tiles94 import save

ROOT = Path("results/narrow158b")
EXE = Path("build/narrow158/capture_narrow.exe")
SHA = "f99fafb6b75af4bda301777c9028d05c318f89a15418f8316db5ac476a7ba4b7"
LAYERS = (0,3,18,19,38,39)


def options():
    args = session147.options()
    assert args==json.loads(session147.BASE.with_suffix(".args").read_bytes())
    return [arg.replace(str(session147.BASE),str(ROOT/"audit")) for arg in args]


def capture():
    assert digest(EXE.read_bytes())==SHA
    args = options()
    idle()
    ROOT.mkdir()
    (ROOT/"args.json").write_text(json.dumps(args))
    (ROOT/"sha").write_text(SHA)
    with (ROOT/"review.log").open("xb") as out:
        subprocess.run([EXE,*args],input=b"next\n"*3,stdout=out,stderr=subprocess.STDOUT,check=True)


def cases():
    trace = read(B/"v147-targets.csv")
    for turn in range(4):
        rounds = [r for r in trace if int(r["turn"])==turn]
        for width in (1,2):
            step = next(i for i,r in enumerate(rounds) if i>=100 and int(r["width"])==width)
            for layer in LAYERS:
                yield turn,step,width,layer


def export():
    assert (ROOT/"sha").read_text()==digest(EXE.read_bytes())==SHA
    assert json.loads((ROOT/"args.json").read_bytes())==options()
    for suffix in (".csv",".bin"):
        assert (ROOT/("audit"+suffix)).read_bytes()==session147.BASE.with_suffix(suffix).read_bytes()
    log = ROOT/"review.log"
    lines = log.read_bytes().decode(errors="replace").splitlines()
    assert "eight_chunks=1" in lines and "ten_chunks=1" not in lines
    turns = review_turns(log,lines)
    save(158,"turns",turns)
    samples = []
    for t,i,w,l in cases():
        raw = (ROOT/f"{t}-{i}-{w}-{l}.bin").read_bytes()
        samples.append(dict(turn=t,step=i,width=w,layer=l,size=len(raw),
                            input_sha256=digest(raw[:8192*w]),output_sha256=digest(raw[8192*w:]),
                            sha256=digest(raw)))
    assert len(list(ROOT.glob("*-*-*-*.bin")))==len(samples)
    save(158,"samples",samples)
    save(158,"checks",[dict(item=k,sha256=digest(path.read_bytes()),size=path.stat().st_size)
                       for k,path in (("engine",EXE),("routes",ROOT/"audit.bin"),("draws",ROOT/"audit.csv"))])


def check():
    checks = read(B/"v158-checks.csv")
    assert checks[0]["sha256"]==SHA and checks[1:]==read(B/"v147-checks.csv")[1:]
    for r,ref in zip(read(B/"v158-turns.csv"),read(B/"v90-turns.csv"),strict=True):
        assert int(r["free"])>=640*2**20 and all(r[k]==v for k,v in ref.items() if k!="free")
    words = 0
    rows = read(B/"v158-samples.csv")
    assert len(rows)==48 and len({r["sha256"] for r in rows})==48
    for case,r in zip(cases(),rows,strict=True):
        assert tuple(int(r[k]) for k in ("turn","step","width","layer"))==case
        _,_,w,l = case
        n = (9216 if l%4==3 else 12352)*w
        assert int(r["size"])==4*(2048*w+n)
        words += n
    print(len(rows),"samples",words,"FP32 outputs")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["capture"],["export"]):
        raise SystemExit("Use assertions. Capture requires the original v147 artifacts.")
    if sys.argv[1:]==["capture"]:
        capture()
    else:
        if sys.argv[1:]:
            export()
        check()
