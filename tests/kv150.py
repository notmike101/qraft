"""Audit the two independent priors, phase traffic, memory and generation counters."""
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

from check150 import get


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(name):
    folder = Path("results",name)
    meta = json.loads((folder/"identity.json").read_text())
    args = meta["args"]
    assert digest(args[0]) == meta["sha256"]
    assert "--bench-load" not in args and "--locality" not in args
    assert digest(args[args.index("--routing-prior")+1]) == "74a7ec982878223ec8f2cdd3fbde1a9103be0069e651a738390fdadc4aa5cebe"
    assert digest(args[args.index("--kv-prior")+1]) == "0923779d3dea1ba3dbe88d80b5c6879cdb8e48b121b514977619b556f084d7a4"
    if "--stripes" in args:
        preset = Path("tools/stripes150.args").read_text().split()
        tail = args[args.index('--pack'):]
        assert sorted(x for x in tail if x not in ('--narrow-list','--bins','--early-graph','--slim','--split-tiles')) == sorted(preset)
    lines=(folder/"log.txt").read_text().splitlines()
    def one(prefix):
        row, = [s for s in lines if s.startswith(prefix)]
        return dict(re.findall(r"(\w+)=([0-9.]+)",row))
    assert int(one("load_ms=")["free"])>=640*1024**2
    kv=one("prompt_kv ")
    assert int(kv["pinned"])==8*37500*8192
    assert int(kv["reclaimed"])==8*(37500-12000)*8192
    assert int(one("bank_init ")["slots"])==235
    prompt, ids, runs=get(name)
    ref_prompt, ref_ids, ref=get("v4-rank-fresh")
    assert prompt==ref_prompt and ids==ref_ids and len(ids)==6
    for r in runs:
        assert r["bank_steps"]==r["visible"] and r["eos"]=="1"
        assert 0<=int(r["kv_misses"])<=8*512*int(r["visible"])
    with (folder/"wddm.csv").open() as f:
        samples=list(csv.DictReader(f))
    assert len(samples)>100
    dedicated=max(int(s["dedicated"]) for s in samples)
    shared=max(int(s["shared"]) for s in samples)
    intentional=int(one("device_weights=")["pinned_weights"])+int(kv["pinned"])
    print("WDDM samples, peak dedicated, peak shared, planned pinned, excess bytes",
          len(samples),dedicated,shared,intentional,shared-intentional)
    print("free after load MiB",int(one("load_ms=")["free"])/2**20)
    print("K/V archive bytes, transition component ms",kv["pinned"],kv["ms"])
    def payload(rows):
        return sum(int(t["link_bytes"])+int(t.get("kv_link_bytes",0)) for t in rows)
    for n in (1,6):
        old,new=payload(ref[:n]),payload(runs[:n])
        print(n,"answers, expert and KV demand bytes before, after, reduction percent",
              old,new,round(100*(1-new/old),3))
    relocation=int(one("relocate ")["host"])
    print("archive + expert initialization + demand payload bytes across six",
          int(kv["pinned"])+relocation+payload(runs))
    print("comparison without archive",3386769408+payload(ref))
    print("Only logical payloads. Excludes metadata, PCIe overhead, prefill sweeps and unrelated I/O.")


if __name__=="__main__":
    check(sys.argv[1])