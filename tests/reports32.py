"""Validate the saved-prefix, profile and production paths for warp reductions and TF32 draft attention."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from compare32 import saved,live,previous,process,pair,traces
from progress150 import collect,COLLECTION
from suite22 import audit

if not __debug__: raise RuntimeError("enable assertions")
r=Path("results")
def log(file):
    return (r/file).read_text(encoding="utf-8-sig")
for width in (1,2,3,4,6,8):
    assert f"exact width={width} logits=5959680" in log("v32-profile.log")
assert "signed_six planes=24 head=1" in log("v32-profile.log")
assert "exact cases=29 state_bytes=66181120 divergent_logits=7201280" in log("v32-rollback.log")
assert "verified forced loads=29966 plane comparisons=89898" in log("v32-rollback.log")
from gates19 import read as finish
from window32 import read as window
for side in "ab":
    _,layers=finish(r/f"v32-finish-{side}.log")
    assert layers=={13:16,14:24}
    assert ("both","16x8x1") in window(side)
probe=log("v32-probe.log").splitlines()[-1]
values=dict(field.split("=") for field in probe.split())
assert values["draft_snapshots"]=="24" and values["logits"]=="11010048"
assert values["repeat"]=="exact" and float(values["rel_l2"])<.01
pair(saved)
assert len({process(k)[1]["sha256"] for k in saved})==1
if "--saved" in sys.argv: sys.exit(0)
traces()
for capture,names in (("v32-selected",("rowDown<14, 128, 5, 2, 14, 4, 0, 2",)),
                      ("v32-window",("windowDots<4, 16","windowValues<16, 8, 1"))):
    counters=Path(f"profiles/{capture}.txt").read_text(encoding="utf-8-sig")
    assert all(name in counters for name in names)
    assert counters.count("Achieved Occupancy")==2
if "--pilot" in sys.argv: sys.exit(0)
pair(previous+live)
assert len({process(k)[1]["sha256"] for k in saved+live})==1
history=(r/"progress150.html").read_text(encoding="utf-8")
data=json.loads(history.split("const data=",1)[1].split(", goal=",1)[0])
assert data==collect(len(COLLECTION))
assert any(t["tag"]=="v32-live-window" for t in data)
if "--fixed" in sys.argv: sys.exit(0)
pair(["agent30-six","agent32-window"],True)
assert audit("cache","agent32-window")[2]
assert process("agent32-window")[1]["sha256"]==process(live[0])[1]["sha256"]
for mode in ("TF32 draft attention","Warp reductions for down projections"):
    assert mode in log("agent32.html")
print("Validated both kernels, profiles, live samples and matching agent session")
