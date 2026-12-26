"""Check that prefill rows, other runs and test data are absent from the answer histogram."""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np


def validate(label):
    folder = Path("results") / label
    info = json.loads((folder/"identity.json").read_text())
    args = info["args"]
    assert info["code"] == 0
    assert hashlib.sha256(Path(args[0]).read_bytes()).hexdigest()==info["sha256"]
    assert {"--answer-counts","--save-routing","--file","--pool"} <= set(args)
    assert not set(args).intersection({"--occupied","--routing-prior","--bench-load","--locality"})
    assert args[args.index("--cache-decay")+1]=="1"
    hashes = json.loads((folder/"source.json").read_text())
    for path in (Path(args[args.index("--file")+1]),folder/"out.txt",folder/"routing.bin"):
        assert hashes[path.name]==hashlib.sha256(path.read_bytes()).hexdigest()
    records = (folder/"log.txt").read_text().splitlines()
    def entries(key):
        return [dict(re.findall(r"(\w+)=(\d+)",line)) for line in records if line.startswith(key)]
    runs, banks, work = entries("run="),entries("bank_steps="),entries("cached=")
    assert len(runs)==len(banks)==len(work)==16
    total=0
    for i,(r,b,c) in enumerate(zip(runs,banks,work)):
        assert int(r["seed"])==903+i and int(r["run"])==i
        assert int(c["evaluated"])==(0 if i else int(r["prompt"]))
        steps=int(r["visible"])-1+int(r["eos"])
        assert steps==int(b["bank_steps"])
        total+=steps
    a = np.fromfile(folder/"routing.bin",np.int32)
    assert list(a[:3])==[0x52545134,1,total]
    h=a[3:].reshape(40,256)
    assert (h.sum(axis=1)==total*8).all() and h.min()>=0 and h.max()<=total
    print(label,len(runs),"samples",runs[0]["prompt"],"input tokens",total,
          "decode steps",int(h.sum()),"selections",sum(int(r["eos"]) for r in runs),"EOS")
    print("All 40 layer totals verified without prompt counts")


if __name__=="__main__":
    validate(sys.argv[1])
