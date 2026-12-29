"""Count nonempty and unused CUDA blocks on real six-chunk gate and down schedules."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

from opening58 import B, digest, read
from reuse82 import visits
from session99 import BASE
from tiles94 import save

# Short name, grid X for each format, current grid Y, candidate Y.
# A smaller grid must visit every remaining slot with a stride of candidate Y.
GRIDS = {
    "gate32": ("gateGrid",64,64,408,320),
    "gate16": ("gateGrid",64,64,256,144),
    "down16": ("project",128,128,816,720),
    "down8": ("project",64,128,256,144),
}


def collect():
    import numpy as np
    import gguf
    model = json.loads(Path("results/v99-files.json").read_text(encoding="utf-8-sig"))[0]
    assert model["Hash"].lower()==read(B/"v58-artifacts.csv")[0]["sha256"]
    tables = {t.name:t.tensor_type.name for t in gguf.GGUFReader(model["Path"]).tensors}
    for l in range(40):
        assert tables[f"blk.{l}.ffn_down_exps.weight"]==("Q5_K" if l<16 else "Q6_K")
    trace = BASE.with_suffix(".bin").read_bytes()
    ref, = [r for r in read(B/"v99-checks.csv") if r["item"]=="routes"]
    assert digest(trace)==ref["sha256"]
    routes = np.frombuffer(trace,dtype=np.uint8).reshape(40,192574,8)
    table = np.array([visits(i) for i in range(1537)],dtype=np.int64)
    for span in read(B/"v99-sweeps.csv"):
        start = int(span["start_token"])
        windows = int(span["chunks"])//6
        for layer in range(2,40):
            ids = routes[layer,start:start+windows*1536]
            assert np.all(np.diff(np.sort(ids,axis=1),axis=1)>0)
            flat = ids.reshape(windows,1536*8).astype(np.int32)
            flat += np.arange(windows,dtype=np.int32)[:,None]*256
            counts = np.bincount(flat.ravel(),minlength=windows*256).reshape(windows,256)
            pairs,singles,_,paired,single,tail = table[counts].sum(axis=1).T
            assert np.all(paired+single+tail==1536*8)
            quads = ((counts+3)//32).sum(axis=1)
            for tag,slots in zip(GRIDS,(quads,pairs-2*quads,pairs,singles),strict=True):
                for live,n in sorted(Counter(map(int,slots)).items()):
                    yield dict(start=start,layer=layer,grid=tag,live=live,windows=n)


def check():
    def route(v):
        r, = [r for r in read(B/f"v{v}-checks.csv") if r["item"]=="routes"]
        return r
    assert route(82)==route(89)==route(99)
    history = [r for r in read(B/"v82-reuse.csv") if r["batch"]=="1536"]
    records = read(B/"v101-grid-counts.csv")
    hist = defaultdict(Counter)
    for r in records:
        key = int(r["start"]),int(r["layer"]),r["grid"]
        live = int(r["live"])
        assert 0<=live<=GRIDS[key[-1]][3] and live not in hist[key] and int(r["windows"])>0
        hist[key][live] = int(r["windows"])
    launch = Counter()
    totals = defaultdict(Counter)
    assert len(history)==114 and len(hist)==114*4
    for item in history:
        start,l,n = (int(item[k]) for k in ("start","layer","windows"))
        pairs,singles,quads = (int(item[k]) for k in ("pairs","singles","potential_quads"))
        for tag,expected in zip(GRIDS,(quads,pairs-2*quads,pairs,singles),strict=True):
            name,x1,x2,limit,cap = GRIDS[tag]
            x = x1 if l<16 else x2  # Q5_K down in layers 0-15, Q6_K in 16-39.
            launch[start,name,x,limit] += n
            slots = hist.pop((start,l,tag))
            assert sum(slots.values())==n and sum(a*b for a,b in slots.items())==expected
            group = totals[tag]
            group.update(launched=n*limit*x,nonempty=expected*x,proposed=n*cap*x,
                         empty_after=sum(max(0,cap-a)*b*x for a,b in slots.items()),
                         second_visit=sum(max(0,a-cap)*b*x for a,b in slots.items()))
    assert not hist
    for r in read(B/"v99-shapes.csv"):
        if r["kernel"] in ("gateGrid","project"):
            key = (int(r["start_token"]),r["kernel"],int(r["grid_x"]),int(r["grid_y"]))
            assert int(r["calls"])==launch.pop(key) and int(r["grid_z"])==1
    assert not launch
    for tag,(_,_,_,limit,cap) in GRIDS.items():
        # Check all legal lengths, including skewed distributions absent from this history.
        for n in range(limit+1):
            assert sorted(i for j in range(cap) for i in range(j,n,cap))==list(range(n))
        c = totals[tag]
        assert c["proposed"]-c["empty_after"]+c["second_visit"]==c["nonempty"]
        print(tag,dict(c),"empty %",round(100*(1-c["nonempty"]/c["launched"]),3),
              "extra visits % of work",round(100*c["second_visit"]/c["nonempty"],3))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save(101,"grid-counts",list(collect()))
    else:
        assert len(sys.argv)==1
    check()