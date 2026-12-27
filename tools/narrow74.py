"""Logical model bytes per verification round, using summed time for each matrix family."""
from collections import Counter
import sys

from opening58 import B, WIDTHS, read
from sweep74 import save

GDN = 30 * (12288 + 64) * (2048 // 32 * 34)
QSA = 10 * (8192 + 512 + 512) * (2048 // 32 * 34)
HEAD = 248320 * (2048 // 256 * 210)


def rates():
    for version in (71,74):
        rounds = Counter(int(r["width"]) for r in read(B/f"v{version}-targets.csv"))
        data = read(B/f"v{version}-verification.csv")
        assert tuple(rounds[w] for w in WIDTHS)==(944,889,241,143,136,76)
        for w in WIDTHS:
            selected = {r["kernel"]:r for r in data if int(r["width"])==w}
            if w==1:
                operations = (("narrowInput",30,GDN),("subwarpInput",10,QSA),("signedHead",1,HEAD))
            else:
                operations = (("jointPanel",40,GDN+QSA),("tileHead",1,HEAD))
            for name,per_round,payload in operations:
                kernel = selected[name]
                assert int(kernel["calls"])==rounds[w]*per_round
                ns,alone = (int(kernel[key]) for key in ("kernel_ns","exclusive_ns"))
                assert 0<=alone<=ns and ns>0
                yield dict(version=version,width=w,rounds=rounds[w],kernel=name,
                           logical_weight_bytes=payload*rounds[w],kernel_ns=ns,exclusive_ns=alone,
                           logical_gb_s=round(payload*rounds[w]/ns,3),us_per_round=round(ns/1000/rounds[w],3),
                           us_per_row=round(ns/1000/rounds[w]/w,3))


def check():
    result = list(rates())
    assert [{k:str(v) for k,v in r.items()} for r in result]==read(B/"v74-narrow.csv")
    for v in (71,74):
        for widths in ((1,2),WIDTHS):
            rows = [r for r in result if r["version"]==v and r["width"] in widths]
            print(v,widths,"logical GB, summed seconds, exclusive seconds",
                  *(round(sum(r[k] for r in rows)/1e9,5)
                    for k in ("logical_weight_bytes","kernel_ns","exclusive_ns")))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("narrow",list(rates()))
    else:
        assert len(sys.argv)==1
    check()
