"""Audit Q8 control code before timing and align Systems with Compute."""
from contextlib import closing
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import median
import sys

from early176 import BINARY
from opening58 import B, digest, read
from reuse97 import CASES, SERIES, compare, issue90, references
from strip73 import identity
from tiles94 import save


def verify(v):
    _,exe,sha = SERIES[v]
    assert digest(exe.read_bytes())==sha
    for (t,l,n,m),r in zip(CASES[v],read(B/"v90-compute.csv"),strict=True):
        data = issue90.SAMPLES/f"{t}-{l}-{n}-{m}.bin"
        assert digest(data.read_bytes())==r["sample_sha256"]
    known = references(v)
    rows = list(compare(v))
    assert len(known)==6 and len(rows)==(14 if v==177 else 12)
    for row in rows:
        if row["symbol"] in known:
            assert row["sha256"]==known.pop(row["symbol"])
    assert not known
    print("Nine samples and six v147 control kernels verified.")


def systems(v):
    base = Path("profiles")/("v176-mixer" if v==176 else f"v{v}-{SERIES[v][0]}")
    identity(base,BINARY if v==176 else SERIES[v][2])
    args = json.loads(base.with_suffix(".args").read_bytes())
    assert args==(["176","profile"] if v==176 else "profile")
    with closing(sqlite3.connect(f"file:{base.as_posix()}.sqlite?mode=ro",uri=True)) as db:
        names = dict(db.execute("SELECT id,value FROM StringIds"))
        rows = list(db.execute("""SELECT start,end,streamId,demangledName,gridX,gridY,gridZ,blockX,blockY,blockZ
                                FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"""))
    assert len({r[2] for r in rows})==1
    last = rows[0][0]
    for ref,(start,end,_,name,x,y,z,b,c,d) in zip(read(B/f"v{v}-compute.csv"),rows,strict=True):
        symbol = names[name].replace("(int)","").replace("(bool)","").split("(")[0]
        if v==176:
            expected = "normalize<0>" if ref["kernel"]=="normalize" else ref["kernel"]
            assert symbol.removeprefix("void ")=="packed_norm::"+expected,symbol
        else:
            assert symbol==ref["kernel"],symbol
        assert str((x,y,z))==ref["grid"] and str((b,c,d))==ref["block"]
        assert last<=start<end
        yield dict(arm=ref["arm"],kernel=ref["kernel"],grid=ref["grid"],ns=end-start,gap_ns=start-last)
        last = end


def check(v):
    rows = read(B/f"v{v}-systems.csv")
    assert len(rows)==(12 if v==176 else 72)
    for r,ref in zip(rows,read(B/f"v{v}-compute.csv"),strict=True):
        assert all(r[k]==ref[k] for k in ("arm","kernel","grid"))
        assert int(r["ns"])>0 and int(r["gap_ns"])>=0
    for arm in range(4):
        sample = [int(r["ns"]) for r in rows if int(r["arm"])==arm]
        stride = 3 if v==176 else 2
        print(v,arm,"Systems summed us by stage",*(sum(sample[i::stride])/1000 for i in range(stride)))


def increments(v):
    # The standard tables pair every treatment with v147. Also compare
    # directly to the signed-only arm, splitting on its own launch order.
    samples = defaultdict(dict)
    for r in read(B/f"v{v}-{SERIES[v][0]}.csv"):
        key = tuple(int(r[k]) for k in ("seed","token","inputs","outputs","pass"))
        arm = int(r["arm"])
        assert arm not in samples[key]
        samples[key][arm] = int(r["slot"]),float(r["us"])
    groups = defaultdict(list)
    for (*case,_),group in samples.items():
        assert sorted(group)==[0,1,2,3]
        groups[tuple(case)].append(group)
    assert len(groups)==18
    for (seed,token,n,m),group in sorted(groups.items()):
        for arm in (2,3):
            def change(first):
                kept = [g for g in group if first is None or (g[1][0]<g[arm][0])==first]
                assert len(kept)==(24 if first is None else 12)
                base,test = [median(g[i][1] for g in kept) for i in (1,arm)]
                return round(100*(test/base-1),6)
            yield dict(seed=seed,token=token,inputs=n,outputs=m,arm=arm,
                       pct=change(None),signed_first=change(True),test_first=change(False))


if __name__=="__main__":
    args = sys.argv[1:]
    if not __debug__ or args not in ([],["export"],["verify","177"],["verify","178"]):
        raise SystemExit("Enable assertions. Use verify before timing or export for local traces.")
    if args[:1]==["verify"]:
        verify(int(args[1]))
        raise SystemExit
    for v in (176,177,178):
        if args:
            save(v,"systems",list(systems(v)))
        check(v)
        if v==176:
            continue
        data = list(increments(v))
        if args:
            save(v,"increments",data)
        assert [{k:str(x) for k,x in r.items()} for r in data]==read(B/f"v{v}-increments.csv")
        for arm in (2,3):
            group = [r for r in data if r["arm"]==arm]
            print(v,arm,"wins against signed",sum(r["pct"]<0 for r in group),
                  "median %, pooled cases / signed first / test first",
                  *(round(median(r[k] for r in group),3) for k in ("pct","signed_first","test_first")))
