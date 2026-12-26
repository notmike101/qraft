"""Collect routing statistics on a separate full replay. Never feed route logs to generation."""
import csv
import json
from pathlib import Path
import subprocess
import sys

from opening58 import B, digest, process, read, signatures
from session59 import idle
from trials63 import validate

LABEL = "agent63-cache-q8tiles63"
BASE = Path("results/v64-route")
EXE = Path("build/v4-v64-route.exe")
LENGTH = 192574
SOURCE = "2165ffb9ebe5291b8dc3df7d6a7853111734e69463b74210dec1538df1a1bca1"


def save(name, rows):
    with (B/f"v64-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def options():
    _,meta = process(LABEL)
    return [*meta["args"][1:],"--audit-prefill",str(BASE.with_suffix(".bin"))]


def capture():
    validate(LABEL,True,True)
    assert not list(BASE.parent.glob(BASE.name+".*"))
    assert digest(EXE.read_bytes())==SOURCE
    assert len(json.loads(Path("results/v64-files.json").read_bytes()))==11
    idle()
    BASE.with_suffix(".args").write_text(json.dumps(options()))
    with BASE.with_suffix(".out").open("xb") as out,BASE.with_suffix(".log").open("xb") as err:
        subprocess.run([EXE,*options()],input=b"next\n"*3,stdout=out,stderr=err,check=True)


def routes():
    import numpy as np
    root,_ = process(LABEL)
    assert json.loads(BASE.with_suffix(".args").read_text())==options()
    assert BASE.with_suffix(".out").read_bytes()==(root/"out.txt").read_bytes()
    lines = BASE.with_suffix(".log").read_text(encoding="utf-8").splitlines()
    for key in ("generated_ids ","bank_steps=","kv_misses=","widths_123468 ","cached="):
        expected = signatures(root,key)
        assert expected and expected==[s for s in lines if s.startswith(key)],key
    runs = [dict(pair.split("=") for pair in s.split()) for s in lines if s.startswith("run=")]
    assert len(runs)==4 and all(int(x["free"])>=640*2**20 for x in runs)
    assert [int(x["visible"]) for x in runs]==[1536,612,1185,1182]
    assert [int(x["eos"]) for x in runs]==[0,1,1,1]
    assert f"audit_prefill tokens={LENGTH} bytes={LENGTH*320}" in lines
    data = np.fromfile(BASE.with_suffix(".bin"),dtype=np.uint8).reshape(40,LENGTH,8)
    assert (np.diff(np.sort(data,axis=2),axis=2)>0).all()
    return data


def group_stats(data):
    import numpy as np
    # The final 318 tokens are processed in two partial launches.
    full = sum(int(r["chunks"]) for r in read(B/"v63-sweeps.csv"))
    assert full*256==192256
    for layer,trace in enumerate(data):
        for first,stop in ((0,269),(269,517),(517,688),(688,full)):
            ids = trace[first*256:stop*256].reshape(-1,2048)
            counts = np.stack([np.bincount(r,minlength=256) for r in ids])
            wide = (counts+3)//8
            tails = (counts>wide*8)
            for size in (8,16):
                pairs = wide//2 if size==16 else np.zeros_like(wide)
                small = wide-2*pairs
                yield dict(layer=layer,first_token=first*256,chunks=len(ids),max_width=size,
                           routes=int(counts.sum()),experts=int((counts>0).sum()),
                           tails=int(tails.sum()),regular=int(small.sum()),pairs=int(pairs.sum()),
                           slots=int((wide*8+tails*4).sum()),peak_routes=int(counts.max()))


def windows(data):
    """Compare grouping within a sweep. These alternatives are offline estimates."""
    import numpy as np
    weights = {r["tensor"]:r for r in read(Path("results/weights.csv")) if r["role"]=="experts"}
    for layer,trace in enumerate(data):
        bits = 4 if layer<24 else 5
        size = 4096*(144 if bits==4 else 176)
        for product in ("gate","up"):
            source = weights[f"blk.{layer}.ffn_{product}_exps.weight"]
            assert source["type"]==f"Q{bits}_K" and int(source["bytes"])==256*size
        for first,stop in ((0,269),(269,517),(517,688),(688,751)):
            ids = trace[first*256:stop*256].reshape(-1,2048)
            rows = np.stack([np.bincount(r,minlength=256) for r in ids])
            for chunks in (1,2,4,8):
                # Reduce the last partial group separately. Never cross a sweep.
                counts = np.add.reduceat(rows,np.arange(0,len(rows),chunks),axis=0)
                long = (counts+3)//8
                pairs = long//2
                tails = counts>long*8
                regular = long-2*pairs
                reads = int((pairs+regular+tails).sum())
                slots = int((long*8+tails*4).sum())
                yield dict(layer=layer,bits=bits,first_token=first*256,max_chunks=chunks,
                           groups=len(counts),routes=int(counts.sum()),slots=slots,
                           tail_tiles=int(tails.sum()),regular_tiles=int(regular.sum()),
                           double_tiles=int(pairs.sum()),gate_up_bytes=reads*2*size,
                           experts=int((counts>0).sum()),max_per_expert=int(counts.max()))


def check_windows(current):
    data = read(B/"v64-windows.csv")
    references = {(r["layer"],r["first_token"]):r for r in current if r["max_width"]=="16"}
    assert len(references)==160 and len(data)==640
    original = 0
    for chunks in (1,2,4,8):
        groups = [r for r in data if int(r["max_chunks"])==chunks]
        assert len(groups)==160 and {(r["layer"],r["first_token"]) for r in groups}==set(references)
        for r in groups:
            ref = references[r["layer"],r["first_token"]]
            assert r["routes"]==ref["routes"]
            assert int(r["groups"])==(int(ref["chunks"])+chunks-1)//chunks
            assert 0<int(r["max_per_expert"])<=256*chunks
            regular,pairs,tails = map(int,(r["regular_tiles"],r["double_tiles"],r["tail_tiles"]))
            assert int(r["slots"])==regular*8+pairs*16+tails*4>=int(r["routes"])
            assert int(r["bits"])==(4 if int(r["layer"])<24 else 5)
            weight = 4096*(144 if r["bits"]=="4" else 176)*2
            assert int(r["gate_up_bytes"])==weight*(regular+pairs+tails)
            if chunks==1:
                original += weight*(regular+2*pairs+tails)
                assert (r["regular_tiles"],r["double_tiles"],r["tail_tiles"])==(ref["regular"],ref["pairs"],ref["tails"])
                assert (r["experts"],r["max_per_expert"])==(ref["experts"],ref["peak_routes"])
        print(chunks,"chunks, slots, gate/up logical bytes, peak expert visits",
              sum(int(r["slots"]) for r in groups),sum(int(r["gate_up_bytes"]) for r in groups),
              max(int(r["max_per_expert"]) for r in groups))
    print("unpaired logical bytes",original)


def check():
    table = read(B/"v64-routing.csv")
    assert len(table)==40*4*2
    check_windows(table)
    for w in (8,16):
        rows = [r for r in table if int(r["max_width"])==w]
        total = lambda key:sum(int(r[key]) for r in rows)
        assert len(rows)==160 and total("routes")==40*751*2048
        assert total("slots")==total("tails")*4+total("regular")*8+total("pairs")*16
        assert all(0<int(r["peak_routes"])<=256 for r in rows)
        print(w,"occupied/full slots, fraction, lists, live experts",
              total("routes"),total("slots"),round(total("routes")/total("slots"),4),
              total("tails"),total("regular"),total("pairs"),total("experts"))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["capture"]:
        capture()
    if sys.argv[1:] in (["capture"],["export"]):
        data = routes()
        save("routing",list(group_stats(data)))
        save("windows",list(windows(data)))
    else:
        assert len(sys.argv)==1
    check()
