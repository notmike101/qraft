"""Check fused gate stores and the three-stage route permutation."""
from pathlib import Path

import fold_routes
import route109

EXE = Path("build/store110/fold_store.exe")
BINARY = "3806b21707e4829b428e73a527e549060db84b7c8d455187534df04d2d653a91"


# Exact before/after signatures for the disqualified v110 comparison.
DRIFT = {
    "9d89889908cb3cefe359af329f837a07ff3c97f1869e0c0e6885c2c5c28c8308":
        "5611d065196bd228ab0960ea0ec419045e9f58ef1fa9e611abc1932717e1da52",
    "42b4f93b398767fdb924ca62a9125f19882de4ddcbd8aaf7901d6109f9c882b5":
        "5ee5a015494554dec976de101e6d486602f4b7981e8676908dfdd8f5f962b6b1",
}


def kernels(bits,arm):
    names = route109.kernels(bits,arm)
    if arm:
        for j in (4,5):
            name,x,y,threads = names[j]
            name = name.replace("gateGrid","storeGrid").replace(", 4, ",", ",1)
            names[j] = name,x,y,threads
    return names


def check_names(names):
    down = [n for n in names if "foldedPair" in n]
    route109.check_names(down)
    assert len(names)==6
    for gate in (12,13):
        for width in (32,16):
            assert any(f"quad_routes9storeGridILi{gate}ELi{width}E" in n for n in names)


if __name__=="__main__":
    fold_routes.check(3)
    route109.run(110,EXE,BINARY,kernels,check_names,DRIFT)
