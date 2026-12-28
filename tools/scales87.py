"""Offline Q8 scale reuse counts. Never change a weight or activation."""
import json
from pathlib import Path
import sys

from opening58 import B, read
from session87 import save

TENSORS = {"attn_qkv_gate":(2048,12288),"attn_q":(2048,8192),
           "ssm_out":(4096,2048),"attn_output":(4096,2048)}
WIDTHS = (4,16,64)


def count(scales,width):
    # Sorting just counts equal 16-bit patterns. Each input column block
    # remains separate. Repeating a scale on another feature does not help.
    import numpy as np
    rows,blocks = scales.shape
    groups = scales.reshape(rows//width,width,blocks).transpose(0,2,1)
    ordered = np.sort(groups,axis=-1)
    duplicates = np.count_nonzero(ordered[...,1:]==ordered[...,:-1],axis=-1)
    return int(duplicates.sum()),int(np.count_nonzero(duplicates))


def inspect():
    import numpy as np
    import gguf
    files = json.loads(Path("results/v87-files.json").read_text(encoding="utf-8-sig"))
    seen = set()
    for record,source in zip(files[:2],read(B/"v58-artifacts.csv")[:2],strict=True):
        path = Path(record["Path"])
        assert path.name==source["file"] and record["Hash"].lower()==source["sha256"]
        reader = gguf.GGUFReader(path)
        for t in reader.tensors:
            parts = t.name.split(".")
            if len(parts)!=4 or parts[0]!="blk" or parts[2] not in TENSORS or parts[3]!="weight":
                continue
            layer,kind = int(parts[1]),parts[2]
            if layer>=40:
                continue
            n,m = TENSORS[kind]
            assert t.tensor_type==gguf.GGMLQuantizationType.Q8_0 and tuple(t.shape)==(n,m)
            assert t.n_bytes==m*(n//32)*34
            assert t.name not in seen
            seen.add(t.name)
            raw = t.data.view(np.uint8).reshape(m,n//32,34)
            scales = raw[:,:,:2].copy().view("<u2").reshape(m,n//32)
            assert np.isfinite(scales.view("<f2")).all()
            for width in (*WIDTHS,m):
                saved,hits = count(scales,width)
                yield dict(layer=layer,tensor=kind,inputs=n,outputs=m,width=width,
                           scales=scales.size,duplicates=saved,groups_with_reuse=hits)


def budget(data):
    # One FP32 product for each position, input element and unique scale
    # pattern. This concrete materialized design must also read the table.
    for r in read(B/"v87-mix.csv"):
        n,m = int(r["inputs"]),int(r["outputs"])
        rows = [s for s in data if int(s["inputs"])==n and int(s["outputs"])==m]
        total = sum(int(s["scales"]) for s in rows if int(s["width"])==4)
        for width in (*WIDTHS,m):
            group = [s for s in rows if int(s["width"])==width]
            repeats = sum(int(s["duplicates"]) for s in group)
            table = [(int(s["scales"])-int(s["duplicates"]))*32*256*4 for s in group]
            assert len(table)*751==int(r["calls"])
            assert sum(table)==(total-repeats)*32*256*4
            yield dict(projection=r["projection"],inputs=n,outputs=m,width=width,
                       layers=len(table),scales=total,duplicates=repeats,
                       duplicate_pct=round(100*repeats/total,6),min_bytes=min(table),
                       mean_bytes=sum(table)//len(table),max_bytes=max(table),
                       sweep_write_bytes=751*sum(table))


def check():
    data = read(B/"v87-scales.csv")
    assert len(data)==80*4
    expected = set()
    for l in range(40):
        keys = ("attn_q","attn_output") if l%4==3 else ("attn_qkv_gate","ssm_out")
        for key in keys:
            for w in (*WIDTHS,TENSORS[key][1]):
                expected.add((l,key,w))
    for r in data:
        n,m = TENSORS[r["tensor"]]
        w = int(r["width"])
        expected.remove((int(r["layer"]),r["tensor"],w))
        assert (int(r["inputs"]),int(r["outputs"]))==(n,m)
        size = int(r["scales"])
        assert size==n*m//32 and m%w==0
        hits = int(r["groups_with_reuse"])
        assert 0<=hits<=size//w and hits<=int(r["duplicates"])<=hits*(w-1)
    assert not expected
    assert [{k:str(v) for k,v in r.items()} for r in budget(data)]==read(B/"v87-reuse-budget.csv")
    for n,m in sorted(set(TENSORS.values())):
        previous = 0
        for w in (*WIDTHS,m):
            rows = [r for r in data if (int(r["inputs"]),int(r["outputs"]),int(r["width"]))==(n,m,w)]
            total = sum(int(r["scales"]) for r in rows)
            saved = sum(int(r["duplicates"]) for r in rows)
            assert previous<=saved
            previous = saved
            print(n,m,w,saved,total,"percent",round(100*saved/total,5))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        data = list(inspect())
        save("scales",data)
        save("reuse-budget",list(budget(data)))
    elif sys.argv[1:]==["test"]:
        import numpy as np
        # Includes distinct signs on zero. Only the two exact repeats
        # in each set of four rows can be shared at width four.
        x = np.array([[1,0],[1,0x8000],[2,3],[2,4]]*2,dtype=np.uint16)
        assert count(x,4)==(4,2)
        assert count(x,8)==(10,2)
        sys.exit()
    else:
        assert len(sys.argv)==1
    check()
