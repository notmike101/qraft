"""Check unprofiled tile + combine timings and separate real-selection NCU replays."""
import csv
import json
from pathlib import Path
from statistics import mean, median
import sys

from basalt70 import functions, instructions
from opening58 import B, digest, read
from order92 import FIELDS, SQUARE
from selection93 import POSITIONS, LAYERS, sample
from strip73 import identity

# The first replay had a signed split index. Record the drift explicitly
# and require a v89 instruction match for both follow-up replays.
SERIES = {
    94: (Path("build/query94/query_tiles.exe"),"43deccf2258ac43df41d5e5ee9311bec6c4bd62d0f2989234d77f1cd72187cd0"),
    95: (Path("build/tiles95/unsigned_tiles.exe"),"7f29d488c0179043689f8f4e394f02722bda655173eb478cc3e7c9bf046a72f6"),
    134: (Path("build/limits134/value_limits.exe"),"cec06b4d9c708d083900bfdf4caa49f23ae77fad0bf21c0d706a523da48e4ad1"),
    132: (Path("build/quads132/value_quads.exe"),"366ea1521b68d8ab903c5df7baccf93e4697d9d4a4cea5eb86d119ae1e477cd4"),
    130: (Path("build/values130/value_pairs.exe"),"7b919c926e36abef4c4a24ee6613c553eee1f1042c631acb6de2f8d60e27709b"),
    96: (Path("build/wide96/wide_tiles.exe"),"a54bf98c8270d86df674b3791e9ea4a7bf6efbfef4d035d925d67a1533883a06"),
}


def variant(v):
    return "arm" if v in (130,132,134) else "width"


def widths(v):
    if v in (130,132,134):
        return (0,1,2,3)
    return (1,16,32,64) if v==96 else (1,2,4,8)


SIGNED_SHA = "252041847bb640cdea11da176da7dfd109e5bcdae3621f9f7078b9975ac1f76d"
PROFILE = [(pos,l) for pos in (38400,116736,190464) for l in (3,19,39)]
PARTS = (32*256+192)*16*258


def save(v,name,rows):
    with (B/f"v{v}-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def samples(v):
    exe,binary = SERIES[v]
    records = read(B/"v93-locality.csv")[::6]
    assert len(records)==90
    for r in records:
        assert digest(sample(int(r["token"]),int(r["layer"])).read_bytes())==r["sha256"]
    assert "ERROR SUMMARY: 0 errors" in Path(f"results/v{v}-memcheck.log").read_text()
    for seed in (v,v+1):
        base = Path(f"results/v{v}-tiles-{seed}")
        identity(base,binary)
        assert not base.with_suffix(".err").read_bytes().strip()
        yield from read(base.with_suffix(".csv"))


def summary(v,rows):
    data = iter(rows)
    for seed in (v,v+1):
        for pos in POSITIONS:
            for layer in LAYERS:
                passes = []
                for p in range(12):
                    index = (p+seed)%4
                    order = SQUARE[3-index if seed%2 else index]
                    batch = {}
                    for j,arm in enumerate(order):
                        r = next(data)
                        assert [int(r[k]) for k in ("seed","token","layer","partial","output","pass","slot","arm")]==[
                            seed,pos,layer,PARTS,256*4096,p,j,arm]
                        assert 0<float(r["us"])<1e6 and min(int(r[k]) for k in ("before_mhz","after_mhz"))>0
                        batch[arm] = float(r["us"])
                    passes.append((order,batch))
                for arm in range(1,4):
                    def pair(reverse):
                        kept = [t for seq,t in passes if reverse is None or (seq.index(arm)<seq.index(0))==reverse]
                        assert len(kept)==(12 if reverse is None else 6)
                        a,b = (median(t[i] for t in kept) for i in (0,arm))
                        return a,b,round(100*(b/a-1),6)
                    a,b,pct = pair(None)
                    yield dict(seed=seed,token=pos,layer=layer,**{variant(v):widths(v)[arm]},baseline_us=a,candidate_us=b,
                               change_pct=pct,control_first_pct=pair(False)[2],candidate_first_pct=pair(True)[2])
    assert next(data,None) is None


def counters(v):
    exe,binary = SERIES[v]
    base = Path(f"profiles/v{v}-tiles")
    identity(base,binary)
    assert json.loads(base.with_suffix(".args").read_bytes())==[str(v),"profile"]
    units,*rows = read(Path(str(base)+"-raw.csv"))
    assert all(r["device__attribute_l2_cache_size"].replace(",","")=="6291456" for r in rows)
    assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in rows})==1
    assert len(rows)==72
    for (pos,l),offset in zip(PROFILE,range(0,72,8),strict=True):
        for arm in range(4):
            for j in range(2):
                r = rows[offset+2*arm+j]
                name = "combine" if j else f"nearby<{widths(v)[arm]}>" if arm else "attendTile<4, 0, 16, 1>"
                if v==130 and arm and not j:
                    name = f"pairedValues<{arm}>"
                if v==132 and not j:
                    name = f"quadValues<{arm}>" if arm else "pairedValues<0>"
                if v==134 and not j:
                    name = ("pairedValues<0>","quadValues<0>","boundedValues","denseValues")[arm]
                assert name in r["Kernel Name"] and r["CC"]=="8.6" and r["Process Name"]==exe.name,r["Kernel Name"]
                yield dict(token=pos,layer=l,**{variant(v):widths(v)[arm]},kernel="combine" if j else "tile",
                           grid=r["Grid Size"],block=r["Block Size"],
                           **{k:r[v].replace(",","") for k,v in FIELDS.items()})


def reference(v=94):
    if v==134:
        return {r["symbol"]:r["sha256"] for r in read(B/"v133-instructions.csv")
                if any(tag in r["symbol"] for tag in ("quadValuesILi0E","pairedValuesILi0E","combineILb0ELb0E"))}
    if v==132:
        return {r["symbol"]:r["sha256"] for r in read(B/"v131-instructions.csv")
                if "pairedValuesILi0E" in r["symbol"] or "combineILb0ELb0E" in r["symbol"]}
    return {r["symbol"]:r["sha256"] for r in read(B/("v121-instructions.csv" if v==130 else "v89-instructions.csv"))
            if "attendTileILi4ELb0ELi16ELi1E" in r["symbol"] or "combineILb0ELb0E" in r["symbol"]}


def specializations(v):
    if v==134:
        return ("boundedValues","denseValues")
    marker = {130:"pairedValues",132:"quadValues"}.get(v,"nearby")
    return tuple(f"{marker}ILi{w}E" for w in widths(v)[1:])


def compare(v):
    exe,binary = SERIES[v]
    assert digest(exe.read_bytes())==binary
    # Integrated builds may include other kernels with the same name.
    # Require the exact measured specializations and control instructions.
    control = reference(v)
    variants = specializations(v)
    names = sorted(n for n in functions(exe) if n in control or any(tag in n for tag in variants))
    for name,(count,sha) in sorted(instructions(exe,names).items()):
        yield dict(symbol=name,count=count,sha256=sha)


def estimate(v,stats):
    # Scale differences of paired sample medians by actual sweep counts.
    # This sizes the opportunity only. Clock and cache state differ in-process.
    control = {130:121,132:131,134:131}.get(v,89)
    sweeps = read(B/f"v{control}-sweeps.csv")
    assert [int(r["chunks"]) for r in sweeps]==[312,288,151]
    for seed in (v,v+1):
        for width in widths(v)[1:]:
            for i,sweep in enumerate(sweeps):
                subset = [r for r in stats if r["seed"]==seed and r[variant(v)]==width
                          and r["token"] in POSITIONS[3*i:3*i+3]]
                assert len(subset)==30
                calls = int(sweep["chunks"])*10
                us = mean(r["candidate_us"]-r["baseline_us"] for r in subset)
                yield dict(seed=seed,**{variant(v):width},start=sweep["start_token"],calls=calls,
                           median_pct=round(median(r["change_pct"] for r in subset),6),
                           mean_delta_us=round(us,6),estimated_delta_ms=round(us*calls/1000,6))


def check(v):
    print("series",v)
    stats = list(summary(v,read(B/f"v{v}-tiles.csv")))
    assert [{k:str(v) for k,v in r.items()} for r in stats]==read(B/f"v{v}-summary.csv")
    expected = list(estimate(v,stats))
    assert [{k:str(val) for k,val in r.items()} for r in expected]==read(B/f"v{v}-estimate.csv")
    for width in widths(v)[1:]:
        cells = [r for r in stats if r[variant(v)]==width]
        pct = [r["change_pct"] for r in cells]
        assert len(pct)==180
        print(width,"wins",sum(a<0 for a in pct),"min/median/max",
              *(round(f(pct),3) for f in (min,median,max)),"by order",
              *(round(median(r[key] for r in cells),3) for key in ("control_first_pct","candidate_first_pct")),
              "by seed",*(round(median(r["change_pct"] for r in cells if r["seed"]==s),3) for s in (v,v+1)))
    raw = read(B/f"v{v}-compute.csv")
    rows = iter(raw)
    for pos,l in PROFILE:
        for width in widths(v):
            for kernel in ("tile","combine"):
                r = next(rows)
                if v in (132,134):
                    grid = (9 if width else 17,4,256)
                elif v==130:
                    grid = (17 if width else 33,4,256)
                else:
                    grid = (33,4,256) if width==1 else (4*width,33,256//width)
                assert [int(r[k]) for k in ("token","layer",variant(v))]==[pos,l,width]
                assert r["kernel"]==kernel and r["block"]=="(256, 1, 1)"
                assert r["grid"]==str(grid if kernel=="tile" else (16,256,1))
                assert int(r["elapsed_ns"])>0 and all(float(r[k])>=0 for k in FIELDS)
    assert next(rows,None) is None
    for width in widths(v):
        group = [r for r in raw if r["kernel"]=="tile" and int(r[variant(v)])==width]
        print(width,"DRAM MB, L2 read M, instructions M, registers, occupancy",
              *(round(sum(float(r[k]) for r in group)/9/1e6,3) for k in ("dram_read","l2_read","inst")),
              *(round(median(float(r[k]) for r in group),3) for k in ("registers","occupancy_pct")))
    if v==134:
        # Check the replay control directly against the retained build.
        base = {r["symbol"]:r["sha256"] for r in read(B/"v131-instructions.csv")}
        assert all(base[k]==h for k,h in reference(v).items() if "quadValues" not in k)
    prior = reference(v)
    assert len(prior)==(3 if v==134 else 2)
    pending = set(specializations(v))
    for r in read(B/f"v{v}-instructions.csv"):
        name = r["symbol"]
        assert int(r["count"])>0 and len(r["sha256"])==64
        if name in prior:
            expected = prior.pop(name)
            # The auxiliary unbounded arm changed when its body was
            # inlined. It cannot stand in for production v133. The actual
            # timing baseline (v131) must still match both original hashes.
            if v==134 and "quadValues" in name:
                assert expected=="dfe301182ec44e709c11dd1fb2b565e065f1c286e39a66e4c7d15ade1b0f8f2c"
                assert int(r["count"])==8248
                expected="dba60c1e63211ebf9249aaf3abe7b7fbb8e5cbe5ea490cdc7d1f1f43308b5fff"
                print("v134 arm 1 differs from v133. Only the v131 pair is an exact baseline.")
            if v==94 and "attendTile" in name:
                assert expected!=SIGNED_SHA
                expected = SIGNED_SHA
            assert expected==r["sha256"],name
        else:
            match, = [tag for tag in pending if tag in name]
            pending.remove(match)
    assert not prior and not pending


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if len(sys.argv)==3 and sys.argv[1]=="export":
        v = int(sys.argv[2])
        data = list(samples(v))
        save(v,"tiles",data)
        stats = list(summary(v,data))
        save(v,"summary",stats)
        save(v,"estimate",list(estimate(v,stats)))
        save(v,"compute",list(counters(v)))
        save(v,"instructions",list(compare(v)))
        check(v)
    else:
        assert len(sys.argv)==1
        for v in SERIES:
            check(v)
