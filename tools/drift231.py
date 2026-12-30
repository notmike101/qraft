"""Compare actual GGUF tensor payloads, including same-format recalibration."""
from pathlib import Path
from hashlib import sha256
from math import prod
import csv
import sys

from layout224 import directory, REVISION
from residency225 import BLOCKS


def scan(root,expected):
    model, = (root/"UD-Q4_K_XL").glob("*00001-of*.gguf")
    with model.open("rb") as f:
        data = f.read(16*2**20)
        offset,tensors = directory(data)
        f.seek(0)
        total = sha256()
        pos = 0
        def consume(n,digest=None):
            nonlocal pos
            assert n>=0
            while n:
                data = f.read(min(n,4*2**20))
                assert data
                total.update(data)
                if digest is not None:
                    digest.update(data)
                pos += len(data)
                n -= len(data)
        records = {}
        for name,(dims,kind,at) in sorted(tensors.items(),key=lambda item:item[1][2]):
            block,bytes_ = BLOCKS[kind]
            assert prod(dims)%block==0
            size = prod(dims)//block*bytes_
            consume(offset+at-pos)
            h = sha256()
            consume(size,h)
            records[name] = (dims,kind,h.hexdigest())
        consume(model.stat().st_size-pos)
        assert total.hexdigest()==expected,model
        print("verified",model.name,total.hexdigest(),len(records),flush=True)
        return records


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    with open("benchmarks/v58-artifacts.csv") as f:
        old_sha = next(csv.DictReader(f))["sha256"]
    with open("benchmarks/v224-layout.csv") as f:
        new_sha, = [r["sha256"] for r in csv.DictReader(f) if r["shard"]=="1" and r["quant"]=="UD-Q4_K_XL"]
    old = scan(Path("C:/models/Qwen4-35B-A3B"),old_sha)
    new = scan(Path("C:/models/Qraft-v35")/REVISION,new_sha)
    assert old.keys()==new.keys()
    rows = []
    for name,(dims,kind,digest) in sorted(old.items()):
        other,t,h = new[name]
        assert dims==other
        rows.append(dict(tensor=name,old_type=kind,new_type=t,changed=int(h!=digest),old_sha256=digest,new_sha256=h))
    print("changed",sum(r["changed"] for r in rows),"same type changes",sum(r["changed"] and r["old_type"]==r["new_type"] for r in rows))
    with open("benchmarks/v231-payloads.csv","x",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
