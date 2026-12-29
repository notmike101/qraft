"""Check Q8 projection and index+selector replays against live controls."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

from basalt70 import functions, instructions
import index98
import issue90
from opening58 import B, digest, read
from order92 import FIELDS, SQUARE
from strip73 import identity
from tiles94 import save

SERIES = {
    178: ("parity",Path("build/six173/parity_fold.exe"),"514ab84aae2f58fdafe3f0ea2dde756447ad2be5fa47e317ed28485ac71e1447"),
    177: ("fold",Path("build/six173/signed_fold.exe"),"5441cb77fe132308f459ffc535e7090f53c47721fc95dffab4b20ee2e461f953"),
    171: ("row",Path("build/row171/row_words.exe"),"6c76c3d641f32d178ad2dc25c14c651b277fed31d6020cab37a3c4a3ece33dc2"),
    167: ("unroll",Path("build/unroll167/unroll_q8.exe"),"ec6cb85ed1f68169d1322a5efd92d3c66fe6b69fc69016caade4e518975a6412"),
    166: ("cache",Path("build/control166/cache_control.exe"),"1d5e3ae231f00cb7469a9cecf8d6fa6f90ea7405ae2b3dfd7bf0152b9d3a99b6"),
    165: ("cache",Path("build/cache165/prompt_cache.exe"),"33e68d291772471fd6c6898e36f32554cfb59ccf5ab15fa9ac62a4d98fe55c22"),
    97: ("span",Path("build/span97/span_q8.exe"),"a71fd89775ad5259ca6eee141a83e1d862487829ff66c13228506c54aafa6661"),
    98: ("score",Path("build/score98/score_strip.exe"),"4093c8d45746d6a0cd617073fb80ee04859502e2669f16ae822e140704f31a6c"),
    141: ("byte",Path("build/bytes141/mixed_bytes.exe"),"72da26d11a9e77a462b7b2ce168ccc041c3f1bcb5e0fde3e2260595dd3ddbadc"),
    140: ("byte",Path("build/bytes140/byte_q8.exe"),"4f2c4c4bd45cbb4c9f1a3e5a4846ed93adb0e492dbfcee87dd2ab2d5737b8e70"),
    136: ("short",Path("build/short136/short_list.exe"),"ace32f5714493426bb9849fb5042653d4a571ddbfcc00965e2e24cb0c968dc74"),
    100: ("expand",Path("build/expand100/expand_q8.exe"),"d5f3de73d488ae4f050e107edb9e324ea4a035629f9344adcdcad1e9b5c4e5f9"),
}
PROBE = Path("build/index97/index_panel.exe")
PROBE_SHA = "5ded5f18f933b39456763dd8fcc68a9686c9112513c320d14c8647962a12e0ff"
Q8 = ((4,16,4,3),(2,32,4,3),(2,32,2,2),(4,32,2,2))
INDEX = ((2,2),(1,4),(2,4),(4,2))
CASES = {97:[(t,l,n,m) for _,_,t,l,n,m in issue90.SAMPLES_ORDER],
         98:[(t,l,0,0) for t,l in index98.CASES]}
CASES[171] = CASES[167] = CASES[166] = CASES[165] = CASES[100] = CASES[140] = CASES[141] = CASES[97]
CASES[136] = CASES[98]
CASES[178] = CASES[177] = CASES[97]


def samples(v):
    tag,exe,sha = SERIES[v]
    assert digest(exe.read_bytes())==sha
    log = Path(f"results/v{v}-memcheck.log").read_text()
    assert "ERROR SUMMARY: 0 errors" in log
    refs = read(B/("v90-compute.csv" if v not in (98,136) else "v98-samples.csv"))
    for (t,l,n,m),r in zip(CASES[v],refs,strict=True):
        if v not in (98,136):
            path = issue90.SAMPLES/f"{t}-{l}-{n}-{m}.bin"
            assert digest(path.read_bytes())==r["sample_sha256"]
            assert f"{t},{l},{n},{m},{256*m}" in log
        else:
            assert digest((index98.SAMPLES/f"{t}-{l}.bin").read_bytes())==r["sha256"]
            assert f"{t},{l},{256*512}" in log
    for seed in (v,v+1):
        base = Path(f"results/v{v}-{tag}-{seed}")
        identity(base,sha)
        assert not base.with_suffix(".err").read_bytes().strip()
        yield from read(base.with_suffix(".csv"))


def summary(v,rows):
    data = iter(rows)
    if v in (100,171):
        source = 147 if v==171 else 89
        chunks = dict(zip(sorted({c[0] for c in CASES[v]}),
                          [int(r["chunks"]) for r in read(B/f"v{source}-sweeps.csv")],strict=True))
    for seed in (v,v+1):
        groups = defaultdict(list)
        for p in range(24):
            index = (p+seed)%4
            order = SQUARE[3-index if seed%2 else index]
            for t,l,n,m in CASES[v][::-1] if seed%2 else CASES[v]:
                batch = {}
                for j,arm in enumerate(order):
                    r = next(data)
                    assert [int(r[k]) for k in ("seed","token","layer","pass","slot","arm")]==[seed,t,l,p,j,arm]
                    if v not in (98,136):
                        assert [int(r[k]) for k in ("inputs","outputs","exact")]==[n,m,256*m]
                    assert 0<float(r["us"])<1e6 and min(int(r[k]) for k in ("before_mhz","after_mhz"))>0
                    batch[arm] = float(r["us"])
                    if v in (100,171):
                        # One weight conversion per product per layer sweep. Count
                        # its full measured cost, without crediting the empty event.
                        assert 0<=float(r["setup_us"])<1e6
                        if arm:
                            batch[arm] += float(r["setup_us"])/chunks[t]
                groups[t,l,n,m].append((order,batch))
        for (t,l,n,m),passes in sorted(groups.items()):
            for arm in range(1,4):
                def pair(reverse):
                    kept = [b for seq,b in passes if reverse is None or (seq.index(arm)<seq.index(0))==reverse]
                    assert len(kept)==(24 if reverse is None else 12)
                    a,b = (median(t[i] for t in kept) for i in (0,arm))
                    return a,b,round(100*(b/a-1),6)
                a,b,pct = pair(None)
                yield dict(seed=seed,token=t,layer=l,inputs=n,outputs=m,arm=arm,baseline_us=a,candidate_us=b,
                           change_pct=pct,control_first_pct=pair(False)[2],candidate_first_pct=pair(True)[2])
    assert next(data,None) is None


def estimate(v,stats):
    source = 147 if v in (165,166,167,171,177,178) else 131 if v in (136,140,141) else 89
    sweeps = read(B/f"v{source}-sweeps.csv")
    products = {(int(r["start_token"]),int(r["inputs"]),int(r["outputs"])):int(r["calls"])
                for r in read(B/f"v{source}-products.csv")}
    for seed in (v,v+1):
        for arm in range(1,4):
            for sweep,t in zip(sweeps,sorted(set(t for t,l,n,m in CASES[v])),strict=True):
                start = int(sweep["start_token"])
                subset = [r for r in stats if (r["seed"],r["arm"],r["token"])==(seed,arm,t)]
                assert len(subset)==3
                def scale(r):
                    if v in (98,136):
                        return int(sweep["chunks"])*10/3
                    return products[start,r["inputs"],r["outputs"]]
                def ms(k):
                    return sum(r[k]*scale(r) for r in subset)/1000
                a,b = ms("baseline_us"),ms("candidate_us")
                yield dict(seed=seed,arm=arm,start=start,control_ms=round(a,6),candidate_ms=round(b,6),
                           estimated_delta_ms=round(b-a,6))


def raw(exe,sha,base,args):
    identity(base,sha)
    assert json.loads(base.with_suffix(".args").read_bytes())==args
    units,*rows = read(Path(str(base)+"-raw.csv"))
    assert units["gpu__time_duration.sum"]=="ns" and len({r["Process ID"] for r in rows})==1
    for r in rows:
        assert r["CC"]=="8.6" and r["Process Name"]==exe.name
        yield dict(kernel=r["Kernel Name"].split("(")[0],grid=r["Grid Size"],block=r["Block Size"],
                   **{k:r[metric].replace(",","") for k,metric in FIELDS.items()})


def counters(v):
    tag,exe,sha = SERIES[v]
    rows = raw(exe,sha,Path(f"profiles/v{v}-{tag}"),"profile")
    for t,l,n,m in CASES[v]:
        for arm in range(4):
            calls = 2+int(bool(arm)) if v==136 else 2 if v in (98,177,178) or (v in (100,171) and arm) else 1
            for _ in range(calls):
                yield dict(token=t,layer=l,inputs=n,outputs=m,arm=arm,**next(rows))
    assert next(rows,None) is None


def probe():
    for t in (38400,116736,190464):
        rows = raw(PROBE,PROBE_SHA,Path(f"profiles/v97-index-{t}"),["256",str(t),"16","35"])
        for r in rows:
            yield dict(token=t,**r)


def check_counters(v):
    rows = iter(read(B/f"v{v}-compute.csv"))
    def check(r,name,grid,block=128):
        assert r["kernel"]=="void "+name and r["grid"]==str(grid) and r["block"]==str((block,1,1)),r
        assert all(float(r[k])>=0 for k in FIELDS)
        assert 0<float(r["issue_pct"])<=100
    for t,l,n,m in CASES[v]:
        for arm in range(4):
            def take():
                r = next(rows)
                assert [int(r[k]) for k in ("token","layer","inputs","outputs","arm")]==[t,l,n,m,arm]
                return r
            if v in (177,178):
                bits = 4 if v==178 else arm
                pack = (f"zipPositions<4, {n}, {n}>" if arm<2 else f"prompt_fold::pack<{n}, {n}, {bits}>")
                check(take(),pack,(n//256,64,1),256)
                name = (f"zippedPrompt<{n}, 4, 4, 16, 4, 3, 0, 128, 0>",f"byte_q8::product<{n}, 5>",
                        f"signed_fold::signedFold<{n}, 2>",f"signed_fold::signedFold<{n}, {bits}>")[arm]
                if v==178 and arm==2:
                    name = f"prompt_fold::projection<{n}, 16, 4, 3, 0, 4>"
                check(take(),name,(4,16,m//64))
            elif v==171 and arm:
                check(take(),f"row_words::repack<{arm}>",(n*m//(131072 if arm==2 else 4096),1,1),256)
                check(take(),f"row_words::project<{n}, {arm}>",(4,16,m//64))
            elif v==100 and arm:
                check(take(),f"expand_q8::unpack<{arm}>",(n*m//(8192 if arm==1 else 1024),1,1),256)
                check(take(),f"expand_q8::project<{n}, {arm}>",(4,16,m//64))
            elif v==167:
                name = "unroll_q8" if arm else "byte_q8"
                mode = (5,1,2,8)[arm]
                check(take(),f"{name}::product<{n}, {mode}>",(4,16,m//64))
            elif v in (165,166) and arm:
                policy = arm if v==165 else 2*(arm-1)
                check(take(),f"prompt_cache::product<{n}, {policy}>",(4,16,m//64))
            elif v in (140,141) and arm:
                check(take(),f"byte_q8::product<{n}, {arm+3*(v-140)}>",(4,16,m//64))
            elif v not in (98,136):
                a,b,u,c = Q8[arm]
                check(take(),f"zippedPrompt<{n}, 4, {a}, {b}, {u}, {c}, 0, 128, 0>",(16//a,256//b,m//64))
            else:
                k,q = INDEX[0 if v==136 else arm]
                check(take(),f"indexPanel<16, {k}, {q}, 0, 1>",(16,256//q,1))
                if v==136 and arm:
                    check(take(),f"short_list::compact<{arm}>",(256,1,1),512)
                    check(take(),"parallelSelect<256, short_list::Status>",(256,1,1),256)
                else:
                    check(take(),"parallelSelect<512, BlockFilter>",(256,1,1),512)
    assert next(rows,None) is None
    if v==97:
        rows = iter(read(B/"v97-index.csv"))
        for t in (38400,116736,190464):
            a,b = next(rows),next(rows)
            assert int(a["token"])==int(b["token"])==t
            check(a,"scoreGroups<8, 2, 0>",(64,128,1))
            check(b,"indexPanel<16, 2, 2, 0, 1>",(16,128,1))
        assert next(rows,None) is None


def references(v):
    if v in (177,178):
        known = references(171)
        known.update(references(167))
        known.update({r["symbol"]:r["sha256"] for r in read(B/"v147-instructions.csv")
                      if r["symbol"].startswith(("_Z12zipPositionsILi4ELi2048E","_Z12zipPositionsILi4ELi4096E"))})
        return known
    if v==167:
        return {r["symbol"]:r["sha256"] for r in read(B/"v147-instructions.csv")
                if "byte_q87product" in r["symbol"]}
    if v in (140,141,165,166,171):
        source = 147 if v in (165,166,171) else 131
        existing = {r["symbol"]:r["sha256"] for r in read(B/f"v{source}-instructions.csv")}
        prior = references(97)
        assert all(existing[k]==sha for k,sha in prior.items())
        return prior
    if v==136:
        return {r["symbol"]:r["sha256"] for r in read(B/"v131-instructions.csv")
                if r["symbol"] in index98.reference()}
    if v==98:
        return index98.reference()
    return {r["symbol"]:r["control"] for r in read(B/"v90-instructions.csv") if "zippedPrompt" in r["symbol"]}


def compare(v):
    _,exe,sha = SERIES[v]
    prior = references(v)
    tags = ("zippedPromptILi2048E","zippedPromptILi4096E") if v==97 else ("indexPanelILi16E",)
    if v==136:
        tags = ("short_list",)
    if v in (140,141):
        tags = ("byte_q87product",)
    if v==167:
        tags = ("unroll_q87product",)
    if v in (165,166):
        tags = ("prompt_cache7product",)
    if v==100:
        tags = ("expand_q8",)
    if v==171:
        tags = ("row_words",)
    if v in (177,178):
        tags = ("signedFoldILi","prompt_fold4packILi2048E","prompt_fold4packILi4096E")
        if v==178:
            tags += ("prompt_fold10projectionILi2048ELi16ELi4ELi3ELb0ELi4E",
                     "prompt_fold10projectionILi4096ELi16ELi4ELi3ELb0ELi4E")
    names = sorted(n for n in functions(exe) if n in prior or any(t in n for t in tags))
    for name,(count,h) in sorted(instructions(exe,names).items()):
        yield dict(symbol=name,count=count,sha256=h,binary=sha)
    if v==97:
        name, = [k for k in index98.reference() if index98.SCORER in k]
        count,h = instructions(PROBE,[name])[name]
        yield dict(symbol=name,count=count,sha256=h,binary=PROBE_SHA)


def check(v):
    tag,exe,sha = SERIES[v]
    stats = list(summary(v,read(B/f"v{v}-{tag}.csv")))
    expected = list(estimate(v,stats))
    for name,rows in (("summary",stats),("estimate",expected)):
        assert [{k:str(x) for k,x in r.items()} for r in rows]==read(B/f"v{v}-{name}.csv")
    prior = references(v)
    assert len(prior)==(6 if v in (177,178) else 2)
    if v==178:
        pending = {f"signedFoldILi{n}ELi4E" for n in (2048,4096)}
        pending.update(f"prompt_fold4packILi{n}ELi{n}ELi4E" for n in (2048,4096))
        pending.update(f"prompt_fold10projectionILi{n}ELi16ELi4ELi3ELb0ELi4E" for n in (2048,4096))
    elif v==177:
        pending = {f"signedFoldILi{n}ELi{i}E" for n in (2048,4096) for i in (2,3)}
        pending.update(f"prompt_fold4packILi{n}ELi{n}ELi{i}E" for n in (2048,4096) for i in (2,3))
    elif v==97:
        prior.update({k:h for k,h in index98.reference().items() if index98.SCORER in k})
        pending = {f"zippedPromptILi{n}ELi4ELi{a}ELi{b}ELi{u}ELi{c}ELb0ELi128ELb0E"
                   for n in (2048,4096) for a,b,u,c in Q8[1:]}
    elif v==136:
        pending = {f"compactILi{i}E" for i in (1,2,3)}
        pending.add("parallelSelectILi256EN10short_list6StatusE")
    elif v==167:
        pending = {f"unroll_q87productILi{n}ELi{i}E" for n in (2048,4096) for i in (1,2,8)}
    elif v in (165,166):
        policies = (1,2,3) if v==165 else (0,2,4)
        pending = {f"prompt_cache7productILi{n}ELi{i}E" for n in (2048,4096) for i in policies}
    elif v in (140,141):
        pending = {f"byte_q87productILi{n}ELi{i+3*(v-140)}E" for n in (2048,4096) for i in (1,2,3)}
    elif v in (100,171):
        pending = {f"projectILi{n}ELi{i}E" for n in (2048,4096) for i in (1,2,3)}
        packing = "repack" if v==171 else "unpack"
        pending.update(f"{packing}ILi{i}E" for i in (1,2,3))
    else:
        pending = {f"indexPanelILi16ELi{k}ELi{q}ELi0ELi1E" for k,q in INDEX[1:]}
    for r in read(B/f"v{v}-replay-isa.csv"):
        name = r["symbol"]
        assert r["binary"]==(PROBE_SHA if v==97 and index98.SCORER in name else sha)
        assert int(r["count"])>0 and len(r["sha256"])==64
        if name in prior:
            assert r["sha256"]==prior.pop(name)
        else:
            match, = [x for x in pending if x in name]
            pending.remove(match)
    assert not pending and not prior
    check_counters(v)
    for arm in range(1,4):
        group = [r for r in stats if r["arm"]==arm]
        pct = [r["change_pct"] for r in group]
        assert len(pct)==18
        print(v,arm,"wins",sum(p<0 for p in pct),"min median max",
              *(round(f(pct),3) for f in (min,median,max)),"order",
              *(round(median(r[k] for r in group),3) for k in ("control_first_pct","candidate_first_pct")),
              "delta ms estimates",*(round(sum(r["estimated_delta_ms"] for r in expected
                                               if (r["arm"],r["seed"])==(arm,s)),2) for s in (v,v+1)))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if len(sys.argv)==3 and sys.argv[1]=="export":
        v = int(sys.argv[2])
        data = list(samples(v))
        stats = list(summary(v,data))
        if v==97:
            save(v,"index",list(probe()))
        save(v,SERIES[v][0],data)
        save(v,"summary",stats)
        save(v,"estimate",list(estimate(v,stats)))
        save(v,"compute",list(counters(v)))
        save(v,"replay-isa",list(compare(v)))
        check(v)
    else:
        assert len(sys.argv)==1
        for v in SERIES:
            check(v)
