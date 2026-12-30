"""Price input and weight sharing together without treating estimates as timings."""
from statistics import stdev
import sys

from issue90 import SAMPLES_ORDER
from opening58 import B,read
from tiles94 import save
from clock209 import HISTORY,pairs
import trials209


def layouts(registers):
    # Whole blocks. Hold the measured baseline's 12 resident warps and
    # four or more warps reading each activation tile. Share each row
    # over at least two groups of 16 positions, keeping four rows/warp.
    limit = 65536//(32*registers)
    for consumers in range(4,limit+1):
        for groups in range(2,limit//consumers+1):
            block = consumers*groups
            if block*(limit//block)==12:
                yield consumers,groups


def price(n,m,consumers,groups,buffers):
    assert n%512==m%4==0 and buffers in (1,2)
    # Charge the baseline for partial position groups and row tiles.
    tiled = (16//groups)*groups*(m//(4*consumers))*(4*consumers)
    fraction = tiled/(16*m)
    vectors = 4*(n//128)
    # One global load and four conversions per float4 vector.
    # No credit for fewer shift instructions or any activation reordering.
    gross = 10*vectors*(1-1/groups)
    staging = 2*vectors*(1+1/groups)
    barriers = n//512*(2 if buffers==1 else 1)
    scratch = buffers*consumers*4*4*16*(32+1)
    return fraction,gross-staging-barriers,scratch


def estimates():
    kernels = read(B/"v212-compute.csv")
    products = read(B/"v209-products.csv")
    regs = {int(r["registers"]) for r in kernels}
    assert regs=={167}
    for name in ("v211","v212"):
        assert max(int(r["registers"]) for r in read(B/f"{name}-compute.csv"))<=168
    # Use 168, the higher measured register count. Shared capacity is
    # reported separately. No credit for unmeasured gains in issue rate.
    for consumers,groups in layouts(168):
        for buffers in (1,2):
            for phase,key,_,_,n,m in SAMPLES_ORDER:
                def sample(arm):
                    r, = [r for r in kernels if r["phase"]==phase and r["projection"]==key and int(r["arm"])==arm]
                    return r
                ref = sample(0)
                observed = sample({4:0,6:2}[consumers])
                begin = {"early":0,"middle":79872,"late":153088}[phase]
                row, = [r for r in products if (int(r["start_token"]),int(r["inputs"]),int(r["outputs"]))==(begin,n,m)]
                assert int(row["rows"])==256*int(row["calls"])
                frac,saved,smem = price(n,m,consumers,groups,buffers)
                inst = float(ref["inst"])/(4*m)
                ratio = 1-saved/inst
                issue = float(ref["issue_pct"])/float(observed["issue_pct"])
                seconds = int(row["elapsed_ns"])/1e9
                yield dict(consumers=consumers,groups=groups,buffers=buffers,phase=phase,projection=key,
                           scratch_bytes=smem,covered=round(frac,8),seconds=seconds,inst_per_warp=int(inst),
                           projected_inst_saved=round(saved,4),same_issue_s=round(seconds*frac*(1-ratio),8),
                           observed_issue_s=round(seconds*frac*(1-ratio*issue),8))


def check():
    rows = list(estimates())
    assert [{k:str(v) for k,v in r.items()} for r in rows]==read(B/"v213-layouts.csv")
    spans = [t for study in (*HISTORY,trials209) for t,_ in pairs(study,True)]
    assert len(spans)==14
    print("Control sample SD",stdev(spans))
    for consumers,groups in layouts(168):
        for buffers in (1,2):
            part = [r for r in rows if r["consumers"]==consumers and r["buffers"]==buffers]
            assert len(part)==9 and all(0<r["covered"]<=1 for r in part)
            print(consumers,groups,buffers,part[0]["scratch_bytes"],
                  *(round(sum(r[k] for r in part),6) for k in ("seconds","same_issue_s","observed_issue_s")))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Optional export.")
    if sys.argv[1:]:
        save(213,"layouts",list(estimates()))
    check()
