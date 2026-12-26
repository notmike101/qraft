"""Verify v28 CUDA, matching work and profile evidence from recorded files."""
import sys
import json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from bias28 import compare
from compare28 import live,previous,saved,traces,pair,process
from progress150 import collect,COLLECTION
from suite22 import audit

if not __debug__:
    raise RuntimeError("enable assertions")

r=Path("results")
compare()
compare("single",True)
log=(r/"v28-profile.log").read_text(encoding="utf-8-sig")
assert "lane_mixer=78 bytes=166133760" in log
for b in (1,2,3,4,6,8):
    assert f"exact width={b} logits=5959680" in log
rollback=(r/"v28-rollback.log").read_text(encoding="utf-8-sig")
assert "exact cases=29 state_bytes=66181120 divergent_logits=7201280" in rollback
assert "verified forced loads=29966 plane comparisons=89898" in rollback
counters=Path("profiles/v28-selected.txt").read_text(encoding="utf-8-sig")
assert counters.count("void tiledGate<")==2
assert Path("profiles/v28-selected.log").read_text(encoding="utf-8-sig").count(" passes")>=2
pair(saved)
assert len({process(k)[1]["sha256"] for k in saved})==1
traces()
if "--pilot" in sys.argv: sys.exit(0)
pair(previous+live)
assert len({process(k)[1]["sha256"] for k in saved+live})==1
history=(r/"progress150.html").read_text(encoding="utf-8")
data=json.loads(history.split("const data=",1)[1].split(", goal=",1)[0])
assert data==collect(len(COLLECTION))
assert any(t["tag"]=="v28-live-bias" for t in data)
if "--fixed" in sys.argv: sys.exit(0)
pair(["agent27-lane","agent28-bias"],True)
assert process("agent28-bias")[1]["sha256"]==process(live[0])[1]["sha256"]
assert audit("cache","agent28-bias")[2]
assert "Fused Q4/Q5 minimum decoding" in (r/"agent28.html").read_text(encoding="utf-8")
for label,expected,steps in [("agent28-retry-fenced",248006,6),("agent28-retry-live",248006,6),("agent28-transfers-live",225882,4)]:
    report=json.loads((r/label/"agent.json").read_text(encoding="utf-8"))
    assert report["bias_gate"] and report["input_tokens"]==expected and len(report["turns"])==steps
    assert report["min_reported_free_MiB"]>=640
    assert process(label)[1]["sha256"]==process(live[0])[1]["sha256"]
strict=r/"agent28-retry-live-inputs"
fenced=r/"agent28-retry-fenced-inputs"
for mask in ("turn-0.txt","action-*.txt","result-*.txt","manifest.json"):
    assert sorted(p.name for p in strict.glob(mask))==sorted(p.name for p in fenced.glob(mask))
    for file in strict.glob(mask):
        assert file.read_bytes()==(fenced/file.name).read_bytes()
assert not (strict/"accept-fence.txt").exists() and (fenced/"accept-fence.txt").exists()
assert (r/"agent28-retry-live/answer-0.txt").read_bytes()==(r/"agent28-retry-fenced/answer-0.txt").read_bytes()
gallery=(r/"agent28-tasks.html").read_text(encoding="utf-8")
assert gallery.count('<article id=')==11 and gallery.count('Generated answer</small>')==50
print("Verified matching work, CUDA tests, rollback, Nsight, and both workloads")
