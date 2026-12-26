"""Validate the saved-prefix, profile and production paths for signed Q6_K."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from compare30 import saved,live,previous,process,pair,traces
from progress150 import collect,COLLECTION
from suite22 import audit

if not __debug__: raise RuntimeError("enable assertions")
r=Path("results")
def log(file):
    return (r/file).read_text(encoding="utf-8-sig")
for width in (1,2,3,4,6,8):
    assert f"exact width={width} logits=5959680" in log("v30-profile.log")
assert "signed_six planes=24 head=1" in log("v30-profile.log")
assert "exact cases=29 state_bytes=66181120 divergent_logits=7201280" in log("v30-rollback.log")
assert "verified forced loads=29966 plane comparisons=89898" in log("v30-rollback.log")
for side in "ab":
    text=log(f"v30-prompt-{side}.log")
    assert "verified CPU vs GPU 220200960 bytes" in text
    assert sum(int(line.split("count=")[1]) for line in text.splitlines() if line.startswith("exact "))==16252928
pair(saved)
assert len({process(k)[1]["sha256"] for k in saved})==1
if "--saved" in sys.argv: sys.exit(0)
traces()
counters=Path("profiles/v30-selected.txt").read_text(encoding="utf-8-sig")
assert counters.count("void rowDown<13, 128, 6, 2, 5, 4, 0>")==4
signed=Path("profiles/v30-six-selected.txt").read_text(encoding="utf-8-sig")
assert signed.count("void rowDown<14, 128, 5, 2, 14, 4, 0>")==2
for capture,n in (("v30-selected",4),("v30-six-selected",2)):
    assert Path(f"profiles/{capture}.log").read_text(encoding="utf-8-sig").count("18 passes")==n
if "--pilot" in sys.argv: sys.exit(0)
pair(previous+live)
assert len({process(k)[1]["sha256"] for k in saved+live})==1
history=(r/"progress150.html").read_text(encoding="utf-8")
data=json.loads(history.split("const data=",1)[1].split(", goal=",1)[0])
assert data==collect(len(COLLECTION))
assert any(t["tag"]=="v30-live-six" for t in data)
if "--fixed" in sys.argv: sys.exit(0)
pair(["agent29-tiles","agent30-six"],True)
assert audit("cache","agent30-six")[2]
for label in ("agent30-six","agent30-ledger-live","agent30-rollout-live","agent30-hot-live","agent30-hot16-live"):
    assert process(label)[1]["sha256"]==process(live[0])[1]["sha256"]
assert "Signed Q6 output head" in log("agent30.html")
print("Validated the layout change, profile, live samples and matching agent session")
