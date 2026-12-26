"""Verify v27 CUDA, matching work and profile evidence from recorded files."""
import sys
import json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from lane27 import hc,joint
from compare27 import live,previous,saved,traces,pair,process
from progress150 import collect,COLLECTION
from suite22 import audit

if not __debug__:
    raise RuntimeError("enable assertions")

r=Path("results")
for side in "ab":
    simple,combined,panels=hc(side,False),hc(side,True),joint(side)
    for b in [1,2,3,4,6,8]:
        for arm in range(22):
            assert simple[b,arm]>0
            if b%2==0:
                assert combined[b,arm]>0
        for q in (0,1):
            for arm in range(11):
                assert panels[q,b,arm]>0
        if b%2==0:
            assert combined[b,3 if b==2 else 12]<combined[b,int(b>=4)]
log=(r/"v27-profile.log").read_text(encoding="utf-8-sig")
assert "lane_mixer=78 bytes=166133760" in log
for b in (1,2,3,4,6,8):
    assert f"exact width={b} logits=5959680" in log
rollback=(r/"v27-rollback.log").read_text(encoding="utf-8-sig")
assert "exact cases=29 state_bytes=66181120 divergent_logits=7201280" in rollback
assert "verified forced loads=29966 plane comparisons=89898" in rollback
counters=Path("profiles/v27-selected.txt").read_text(encoding="utf-8-sig")
assert counters.count("void laneHC<5, 8, 13, 2>")==2
assert Path("profiles/v27-selected.log").read_text(encoding="utf-8-sig").count("18 passes")==2
pair(saved)
assert len({process(k)[1]["sha256"] for k in saved})==1
traces()
if "--pilot" in sys.argv: sys.exit(0)
pair(previous+live)
assert len({process(k)[1]["sha256"] for k in saved+live})==1
history=(r/"progress150.html").read_text(encoding="utf-8")
data=json.loads(history.split("const data=",1)[1].split(", goal=",1)[0])
assert data==collect(len(COLLECTION))
assert any(t["tag"]=="v27-live-lanes" for t in data)
if "--fixed" in sys.argv: sys.exit(0)
pair(["agent25-multi","agent27-lane"],True)
assert process("agent27-lane")[1]["sha256"]==process(live[0])[1]["sha256"]
assert audit("cache","agent27-lane")[2]
assert "Vectorized residual projections" in (r/"agent27.html").read_text(encoding="utf-8")
print("Verified matching work, CUDA tests, rollback, Nsight, and both workloads")
