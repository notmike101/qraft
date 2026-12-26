"""Hindsight bounds for the first answer only. No engine inputs are written."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from locality import weights
from traffic150 import extract, initial_residents


def analyze(label):
    folder = Path("results") / label
    trace = Path("results/v2-interleave")
    for name in ("prompt_ids", "generated_ids"):
        assert extract(folder, name) == extract(trace, name)
    args = json.loads((folder / "identity.json").read_text())["args"]
    slots = int(extract(folder, "bank_init")[0].split()[1].split("=")[1])
    path = args[args.index("--routing-prior")+1]
    prior = np.fromfile(path,np.int32)[3:].reshape(40,256)
    resident = initial_residents(prior,slots,args)
    routes = np.fromfile(trace/"access-0",np.int32).reshape(-1,5440)[:,:320].reshape(-1,40,8)
    with (folder/"timings.csv").open() as f:
        first = next(csv.DictReader(f))
    assert len(routes) == int(first["bank_steps"]) and int(first["seed"]) == 16
    print(label, "first answer steps", len(routes), "including EOS decision")
    for steps in (64,len(routes)-1,len(routes)):
        used = np.zeros_like(prior,dtype=bool)
        used[np.arange(40)[:,None],routes[:steps]]=True
        compulsory = used & ~resident
        need = int(weights@compulsory.sum(axis=1))
        print(steps, "distinct", int(used.sum()), "initially absent", int(compulsory.sum()),
              "bytes", need, "MB/step", round(need/steps/1e6,4))
        ideal = 0
        for lo,hi in ((0,16),(16,24),(24,40)):
            n = int(used[lo:hi].sum())
            capacity = slots*(hi-lo)
            ideal += max(n-capacity,0)*weights[lo]
            print(" pool",lo,hi,"distinct",n,"capacity",capacity,
                  "absent with prior",int(compulsory[lo:hi].sum()))
        print("hindsight compulsory bytes",ideal,"MB/step",round(ideal/steps/1e6,4))
    assert need <= int(first["link_bytes"])
    print("additional fills beyond initial absence",int(first["misses"])-int(compulsory.sum()),
          "bytes",int(first["link_bytes"])-need)


if __name__=="__main__":
    analyze(sys.argv[1])