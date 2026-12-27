"""Check and summarize the v77 isolated Q8 probe. No model or GPU required."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median
import sys

from opening58 import B, digest, read

BINARY = "dd66f9ab01bbb851ca449223ebcd9eecbd08af1d5d72f84ec86c8d789ac2e48f"
SHAPES = {
    "blk.0.hc_attn_down_inject.weight":(8192,260),
    "blk.0.hc_attn_up.weight":(256,8192),
    "blk.0.ffn_up_shexp.weight":(2048,512),
    "blk.0.ffn_down_shexp.weight":(512,2048),
    "blk.0.attn_qkv_gate.weight":(2048,12288),
    "blk.3.attn_q.weight":(2048,8192),
    "blk.0.ssm_out.weight":(4096,2048),
}
SEEDS = range(77,81)


def ownership():
    # Entries are (logical output, set of original lanes already summed).
    for bits in (1,2,3,4):
        low = 32>>bits
        mask = 32-low
        slots = [[(i^(lane&mask),1<<lane) for i in range(32)] for lane in range(32)]
        for d in (16,8,4,2,1):
            def pair(lane,i):
                a = i if mask&d else i+(lane&d)
                b = i+d if mask&d else a
                x,p = slots[lane][a]
                y,q = slots[lane^d][b]
                assert x==y and not (p&q)
                assert p==sum(1<<k for k in range(lane%(2*d),32,2*d))
                return x,p|q
            slots = [[pair(lane,i) for i in range(d)] for lane in range(32)]
        assert slots==[[(lane,2**32-1)] for lane in range(32)]


def report(rows):
    data = iter(rows)
    samples = defaultdict(list)
    for seed in SEEDS:
        for batch in (256,240,1536):
            for key,(n,m) in SHAPES.items():
                if batch==1536 and "shexp" not in key:
                    continue
                for p in range(10):
                    reverse = (p+seed)%2
                    for j in range(7):
                        arm = 6-j if reverse else j
                        r = next(data)
                        assert r["key"]==key
                        assert [int(r[k]) for k in ("n","m","batch","seed","pass","arm","exact")]==[
                            n,m,batch,seed,p,arm,batch*m]
                        assert 0<float(r["us"])<1e6
                        samples[key,batch,seed,reverse,arm].append(float(r["us"]))
    assert next(data,None) is None
    for k,b in dict.fromkeys(idx[:2] for idx in samples):
        def times(i):
            return [median(samples[k,b,s,o,i]) for s in SEEDS for o in (0,1)]
        base = times(0)
        print(k,b,"median change %",*(round(median(100*(v/u-1) for v,u in
              zip(times(i),base,strict=True)),2) for i in range(1,7)))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    ownership()
    output = B/"v77-fold.csv"
    if sys.argv[1:]==["export"]:
        assert digest(Path("build/fold77/prompt_fold.exe").read_bytes())==BINARY
        rows = []
        for seed in SEEDS:
            base = Path(f"results/v77-fold-{seed}")
            assert not base.with_suffix(".err").read_bytes().strip()
            rows.extend(read(base.with_suffix(".csv")))
        report(rows)
        with output.open("w",encoding="utf-8",newline="") as out:
            writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        assert len(sys.argv)==1
        report(read(output))
