"""Check which launches disappear from the live proposer and the complete replay."""
import sys
from draft220 import NAMES,capture
from tiles94 import save
from opening58 import B,read

KERNELS = (*NAMES,"joinedRms","joinedRotate")
PRODUCERS = ("conv","stagedRms","normRotate","publishAccepted","joinedRms","joinedRotate")


def check():
    rows = read(B/"v223-producers.csv")
    for v in ("222","223"):
        group = {r["kernel"]:r for r in rows if r["version"]==v}
        assert list(group)==["draft_ranges",*KERNELS]
        def count(k):
            return int(group[k]["calls"])
        assert count("draft_ranges")==1919 and count("embed")==6435 and count("stageAccepted")==2420
        forwards,commits = count("embed"),count("stageAccepted")
        joined = v=="223"
        assert count("conv")==forwards*(1 if joined else 10)
        assert count("publishAccepted")==(0 if joined else 5*commits)
        assert count("joinedRms" if joined else "stagedRms")==11*forwards+commits
        assert count("joinedRotate" if joined else "normRotate")==10*forwards+5*commits
        assert count("stagedRms" if joined else "joinedRms")==0
        assert count("normRotate" if joined else "joinedRotate")==0
        print(v,"live draft wall ms",int(group["draft_ranges"]["ns"])/1e6,
              "contained producer launches",sum(int(group[k]["inside_calls"]) for k in PRODUCERS),
              "summed contained producer ms",sum(int(group[k]["inside_ns"]) for k in PRODUCERS)/1e6)
    print("Launches removed across the whole trace incl. teacher forcing",9*forwards+5*commits)


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("Enable assertions. Optional export.")
    if sys.argv[1:]:
        save(223,"producers",[r for v in (222,223) for r in capture(v,KERNELS)])
    check()
