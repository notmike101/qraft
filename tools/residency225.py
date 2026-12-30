"""Necessary fit condition. Replay v223 reservation, layer order and device guard."""
from layout224 import directory, QUANTS, header, index
import csv
from math import prod
from pathlib import Path

# Without re-encoding. GGUF block widths and payload bytes.
BLOCKS = dict(Q8_0=(32,34),Q6_K=(256,210),Q5_K=(256,176),Q4_K=(256,144),
              F32=(1,4),BF16=(1,2),F16=(1,2),IQ4_NL=(32,18),IQ4_XS=(256,136))
MIB = 2**20
CASES = {
    "fixed":(23718789120,3981022724,18962898112,10,12),
    "cache":(23481810944,5194020356,17503280320,13,15),
}


def footprint(tensors,host):
    pinned = dev = 0
    for key,(dims,kind,_) in tensors.items():
        if key=="token_embd.weight" or key.startswith("blk.40."):
            continue
        block,width = BLOCKS[kind]
        assert dims[0]%block==0
        size = (prod(dims)//block*width+255)//256*256
        if "_exps." in key and int(key.split(".")[1])<host:
            pinned += size
        else:
            dev += size
    return dev,pinned


def simulate():
    with open("C:/models/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf","rb") as f:
        old = directory(f.read(16*MIB))[1]
    for q in ("v223",*QUANTS):
        tensors = old if q=="v223" else directory(header(next(f for f in index() if f["rfilename"].startswith(q+"/") and "00001-of" in f["rfilename"])))[1]
        for case,(available,reserve,weights,layers,limit) in CASES.items():
            # DeviceModel adds the directories both to reserve and then to dev.
            overhead = (256*3+64+6)*4*40+256
            assert weights==footprint(old,layers)[0]+overhead
            reserve += overhead
            for n in range(41):
                dev,pinned = footprint(tensors,n)
                margin = available-reserve-640*MIB-dev-overhead
                if margin>=0:
                    break
            if q=="v223":
                assert n==layers
            yield dict(quant=q,workload=case,initial_free=available,reserve=reserve,
                       min_host_layers=n,host_limit=limit,within_limit=int(n<=limit and margin>=0),
                       margin_at_limit=available-reserve-640*MIB-footprint(tensors,limit)[0]-overhead,
                       bytes_off_device=pinned,device_weights=dev+overhead)


if __name__=="__main__":
    rows = list(simulate())
    for r in rows:
        print(r["quant"],r["workload"],r["min_host_layers"],r["host_limit"],round(r["margin_at_limit"]/MIB))
    with Path("benchmarks/v225-residency.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
