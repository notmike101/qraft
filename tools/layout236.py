"""Estimate placement for the remaining K profiles from verified manifest metadata.
This is a necessary device-weight condition, not performance or quality evidence.
"""
from itertools import groupby
from hashlib import sha256
from layout224 import header, directory, REVISION
from fetch236 import shards
from residency225 import CASES, footprint, MIB
from storage226 import save


def layout(q):
    first,second=shards(q)
    a,b=header(first),header(second)
    model=directory(a)[1]
    ple=directory(b)[1]["per_layer_token_embd.weight"][1]
    assert len(model)==911
    def bands(op):
        values=[model[f"blk.{i}.ffn_{op}_exps.weight"][1] for i in range(40)]
        return " ".join(f"{kind}x{len(list(g))}" for kind,g in groupby(values))
    assert bands("up")==bands("gate")
    overhead=(256*3+64+6)*4*40+256
    for label,(available,reserve,_,_,_) in CASES.items():
        # Same directory accounting as DeviceModel and v225. Stage Q5_1
        # (96-byte) or Q8_0 (136-byte) PLE rows instead of IQ4_NL (72).
        width=dict(Q5_1=96,IQ4_NL=72,Q8_0=136)[ple]
        reserve+=overhead+256*(16+16*width-2308)
        margin=lambda n:available-reserve-640*MIB-footprint(model,n)[0]-overhead
        n=next(i for i in range(41) if margin(i)>=0)
        yield dict(profile=q,workload=label,revision=REVISION,
                   model_sha256=first["lfs"]["sha256"],ple_sha256=second["lfs"]["sha256"],
                   first_header=sha256(a).hexdigest(),second_header=sha256(b).hexdigest(),
                   first_bytes=first["size"],second_bytes=second["size"],ple=ple,
                   token=model["token_embd.weight"][1],output=model["output.weight"][1],
                   gdn=model["blk.0.attn_qkv_gate.weight"][1],gate_and_up=bands("gate"),down=bands("down"),
                   minimum_layers=n,estimated_margin_bytes=margin(n),within_16=int(n<=16))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    quants=("UD-Q4_K_S","UD-Q4_K_M","UD-Q5_K_S","UD-Q5_K_M","UD-Q5_K_XL","UD-Q6_K")
    save("benchmarks/v236-layout.csv",[r for q in quants for r in layout(q)])
