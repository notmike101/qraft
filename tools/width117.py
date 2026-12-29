"""Compare observed target widths without attributing overlapping GPU time twice."""
from statistics import median
import sys

from opening58 import B, read

# Match operations across the scalar and panel paths in Engine::hc and
# Engine::moe. The scalar teamDown writes the low mixer, not the MoE output.
GROUPS = {
    "inputs": "narrowInput subwarpInput jointPanel",
    "outputs": "outputProjection splitOutput",
    "expert_gate": "singleGate tiledGate coldGate",
    "expert_down": "jointDown panelDown weighted",
    "route_lookup": "routePanel warpRouter lookupBank",
    "copy_planes": "copyPlanes",
    "residual": "teamDown laneHC injectTile mixRows hcDown hcMix inject norm mix",
    "index": "indexProjection indexPanel prepareIndex scoreGroups parallelSelect registerSelect",
    "attention": "attendTile combine rope pageGather pageHistogram pageOffsets",
    "recurrent": "bankDelta convolution gated prepareOne prepareJournal",
    "vocabulary": "signedHead tileHead",
    "other": "activate candidates expand fill gemv packInputs packedMatrix pleGate pleRows resolve resolveBlock traceMixed wideDown",
    "concurrent": "overlap",
}
VERSIONS = (105,112,114,117)


def cost(version,width):
    targets = [r for r in read(B/f"v{version}-targets.csv") if int(r["width"])==width]
    rounds = len(targets)
    assert rounds=={1:944,2:889}[width]
    rows = [r for r in read(B/f"v{version}-verification.csv") if int(r["width"])==width]
    by_name = {r["kernel"]:r for r in rows}
    assert len(rows)==len(by_name)
    expected = {"teamDown":78,"jointDown":40,"singleGate":40,"narrowInput":30,"subwarpInput":10,
                "outputProjection":40,"signedHead":1} if width==1 else {
                "laneHC":78,"injectTile":78,"panelDown":40,"weighted":40,"coldGate":40,
                "tiledGate":40,"jointPanel":40,"splitOutput":40,"tileHead":1}
    for k,count in expected.items():
        assert int(by_name[k]["calls"])==count*rounds
    busy = sum(int(t["busy_ns"]) for t in targets)
    assert sum(int(r["exclusive_ns"]) for r in rows)==busy
    values = {}
    for group,names in GROUPS.items():
        kernels = [by_name.pop(k) for k in names.split() if k in by_name]
        assert kernels
        values[group] = tuple(sum(int(k[field]) for k in kernels)
                              for field in ("kernel_ns","exclusive_ns"))
    assert not by_name and sum(v[1] for v in values.values())==busy
    values["busy"] = (0,busy)
    return {k:tuple(value/rounds/1000 for value in pair) for k,pair in values.items()}


def compare():
    names = [k for group in GROUPS.values() for k in group.split()]
    assert len(names)==len(set(names))
    costs = [(cost(v,1),cost(v,2)) for v in VERSIONS]
    print("Means per round in us. Medians over",VERSIONS,"and range of paired differences.")
    print("family         sum-1   sum-2  excl-1  excl-2  delta    min    max")
    for k in (*GROUPS,"busy"):
        diff = [b[k][1]-a[k][1] for a,b in costs]
        fields = [median(pair[w][k][i] for pair in costs) for i in (0,1) for w in (0,1)]
        if k in ("busy","concurrent"):
            fields[:2] = [None,None]
        print(f"{k:13}",*("      -" if t is None else f"{t:7.1f}"
                            for t in (*fields,median(diff),min(diff),max(diff))))


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=1:
        raise SystemExit("Run without options and with assertions enabled.")
    compare()
