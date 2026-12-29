"""Price each changed region on two complete Systems traces without double counting."""
from collections import Counter
import sys

from opening58 import B, read
from session192 import BASE, save
from timeline71 import compute
from wall190 import family as shared


def classify(name,x,y,z):
    if "first_rows::" in name:
        return "layer0"
    if any("packed_norm::"+k in name for k in ("normalize<","injectPacked<","parityDown(","parityUp<")):
        return "mixer"
    if shared(name,x,y,z)!="other" or "shared_strip::activatePack" in name:
        return "shared"
    if "signed_fold::signedFold" in name and (x,y,z)==(8,128,4):
        return "shared"
    if "prompt_fold::pack" in name and (x,y,z)==(8,512,1):
        return "shared"
    return "other"


def baseline():
    # The v147 layer-zero projection has no unique symbol. The v191 audit
    # identified those calls using the exact sequence after token expansion.
    for r in read(B/"v191-review.csv"):
        if r["version"]!="147":
            continue
        total=lambda suffix:sum(int(r[k+suffix+"_ns"]) for k in ("pack","product"))
        yield dict(version=147,start_token=int(r["start_token"]),family="layer0",
                   calls=int(r["calls"])*2,summed_ns=total(""),alone_ns=total("_alone"),
                   with_copy_ns=total("_copy"))
    for series,family in [(187,"mixer"),(190,"shared")]:
        data=read(B/f"v{series}-review.csv")
        for span in read(B/"v147-sweeps.csv"):
            start=span["start_token"]
            rows=[r for r in data if r["version"]=="147" and r["start_token"]==start]
            yield dict(version=147,start_token=int(start),family=family,
                       **{k:sum(int(r[k]) for r in rows) for k in ("calls","summed_ns","alone_ns","with_copy_ns")})


def export():
    rows=list(baseline())
    for r in compute({192:BASE},classify,by_grid=True):
        if r["family"] in ("layer0","mixer","shared"):
            rows.append({k:r[k] for k in rows[0]})
    save("impact",rows)


def check():
    data=read(B/"v192-impact.csv")
    ref=list(baseline())
    assert len(data)==2*len(ref)==18
    assert data[:len(ref)]==[{k:str(v) for k,v in r.items()} for r in ref]
    for v in (147,192):
        totals=Counter()
        for s in read(B/f"v{v}-sweeps.csv"):
            n=int(s["chunks"])
            w=(n//8)*38
            expected={"layer0":n*(2 if v==147 else 5),"mixer":240*n,"shared":w*(8 if v==147 else 7)}
            for r in data:
                if int(r["version"])!=v or s["start_token"]!=r["start_token"]:
                    continue
                name=r["family"]
                assert int(r["calls"])==expected.pop(name),r
                assert int(r["summed_ns"])>=int(r["alone_ns"])+int(r["with_copy_ns"])>0
                for k in ("summed_ns","alone_ns","with_copy_ns"):
                    totals[name,k]+=int(r[k])
            assert not expected,expected
        print(v,"summed / sole kernel without transfers / sole kernel with transfers (s)")
        for name in ("layer0","mixer","shared"):
            print(name,*(round(totals[name,k]/1e9,6) for k in ("summed_ns","alone_ns","with_copy_ns")))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Export needs the v192 trace.")
    if sys.argv[1:]:
        export()
    check()
