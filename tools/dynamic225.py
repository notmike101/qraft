"""Fresh Dynamic 3.5 fixed workload. Compare weights separately from storage modes."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from bench import run
from session59 import idle

ROOT = Path("results")
ARGS = json.loads(Path("benchmarks/v223-args.json").read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(name):
    path = ROOT/name
    info = json.loads((path/"identity.json").read_text())
    assert info["args"][1:]==ARGS and info["code"]==0
    log = (path/"log.txt").read_text().splitlines()
    def entries(k):
        return [s for s in log if s.startswith(k)]
    def fields(s):
        return dict(re.findall(r"(\w+)=([0-9.]+)",s))
    prompt, = entries("prompt_ids ")
    assert len(prompt.split())==150001
    assert entries("cached=")==["cached=0 evaluated=150000"]+["cached=150000 evaluated=0"]*5
    rows = entries("run=")
    assert len(rows)==6
    for i,(s,ids,ms,per) in enumerate(zip(rows,entries("generated_ids "),entries("visible_ms "),entries("per_round_ms "),strict=True)):
        stats = fields(s)
        t = list(map(float,ms.split()[1:]))
        assert int(stats["seed"])==16+i and int(stats["free"])>=640*2**20
        assert len(t)==int(stats["visible"])==len(ids.split())-1 and all(a<=b for a,b in zip(t,t[1:]))
        assert abs(1000*(len(t)-1)/(t[-1]-t[0])-float(stats["gen_tps"]))<.001
        yield dict(name=name,exe_sha256=info["sha256"],prompt_sha256=digest(prompt.encode()),
                   ids_sha256=digest(ids.encode()),output_sha256=digest((path/"out.txt").read_bytes()),
                   wall_s=info["wall"],load_ms=fields(entries("diagnostic=")[0])["load_ms"],
                   prefill_ms=fields(entries("prefill_ms=")[0])["prefill_ms"],
                   host_layers=fields(entries("device_weights=")[0])["host_layers"],
                   elapsed_ms=t[-1]-t[0],verify_ms=per.split()[2],**stats)


def report(names,filename):
    allrows = []
    for name in names:
        rows = list(read(name))
        allrows.extend(rows)
        n = sum(int(r["visible"])-1 for r in rows)
        print(name,rows[0]["prefill_ms"],n*1000/sum(r["elapsed_ms"] for r in rows),
              "visible intervals/round",n/sum(int(r["rounds"]) for r in rows),
              "EOS",sum(int(r["eos"]) for r in rows),"min MiB",min(int(r["free"]) for r in rows)/2**20)
    assert len({r["prompt_sha256"] for r in allrows})==1
    if filename:
        with open(filename,"x",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=allrows[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(allrows)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--launch",type=Path)
    ap.add_argument("--csv")
    args = ap.parse_args()
    if args.launch:
        assert args.launch.is_file() and len(args.names)==1
        os.environ["QWEN_EXE"] = str(args.launch.resolve())
        idle()
        run(args.names[0],ARGS)
    report(args.names,args.csv)
