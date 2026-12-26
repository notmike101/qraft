"""Validate alternate-order measurements on a 150K prompt-state replay."""
from pathlib import Path
import csv
import hashlib
import json
import statistics as st
import sys

root = Path("results")
def rows(label):
    folder = root / label
    with (folder / "timings.csv").open() as f:
        return list(csv.DictReader(f))

def ids(label):
    return [l for l in (root / label / "log.txt").read_text().splitlines()
            if l.startswith(("prompt_ids ", "generated_ids "))]

def verify(labels):
    assert len(labels)==4
    ref = "v2-control"
    original = ids(ref)
    expected = (root/ref/"out.txt").read_bytes()
    rates = []
    run_args = []
    hashes = set()
    last = ""
    for label in labels:
        folder = root/label
        info = json.loads((folder/"identity.json").read_text())
        args = info["args"]
        assert info["code"] == 0 and last < info["started"]
        last = info["started"]
        assert hashlib.sha256(Path(args[0]).read_bytes()).hexdigest()==info["sha256"]
        hashes.add(info["sha256"])
        assert "--sample" in args and "--bench-load" in args
        assert args[args.index("--ctx")+1]=="150512" and args[args.index("--tokens")+1]=="512"
        assert ids(label)==original and (folder/"out.txt").read_bytes()==expected
        run_args.append(args[1:])
        data = rows(label)
        assert len(data)==6
        assert all(int(r["seed"])==i+16 and int(r["cached"])==150000 and r["evaluated"]=="0" and r["eos"]=="1"
                   for i,r in enumerate(data))
        rates.append([float(r["gen_tps"]) for r in data])
        print(label, "first", rates[-1][0], "warm median", st.median(rates[-1][1:]))
    assert len(hashes)==1 and run_args[0]==run_args[3] and run_args[1]==run_args[2]
    added = set(run_args[1])-set(run_args[0])
    assert len(added)==1 and [x for x in run_args[1] if x not in added]==run_args[0]
    print("flag",added.pop(),"sha256",hashes.pop())
    for a,b in ((0,1),(3,2)):
        gains = [round(new-old,3) for new,old in zip(rates[b],rates[a])]
        print(labels[b], "minus",labels[a],"same-seed gains",gains,"median warm gain",st.median(gains[1:]))


if __name__=="__main__":
    verify(sys.argv[1:])
