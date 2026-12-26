"""Check archived v29 model identity, hardware captures and output fidelity."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from compare29 import saved,live,previous,process,pair,traces
from mma29 import read
from progress150 import collect,COLLECTION
from suite22 import audit

if not __debug__: raise RuntimeError("enable assertions")
r=Path("results")
for side in "ab":
    assert set(read(side))=={(6144,2048,8),(2048,6144,8),(2048,2048,8),(512,2048,8),
                             (256,2048,8),(65536,2048,7),(2048,10240,8)}
probe=(r/"v29-probe.log").read_text(encoding="utf-8-sig")
assert "draft_snapshots=24 logits=11010048" in probe and "repeat=exact" in probe
assert "draft_tiles=36 bytes=750780416" in probe
counters=Path("profiles/v29-selected.txt").read_text(encoding="utf-8-sig")
assert counters.count("void draftTile<")==7
assert Path("profiles/v29-selected.log").read_text(encoding="utf-8-sig").count("18 passes")==7
pair(saved)
traces()
assert len({process(k)[1]["sha256"] for k in saved})==1
if "--pilot" in sys.argv: sys.exit(0)
pair(previous+live)
assert len({process(k)[1]["sha256"] for k in saved+live})==1
history=(r/"progress150.html").read_text(encoding="utf-8")
data=json.loads(history.split("const data=",1)[1].split(", goal=",1)[0])
assert data==collect(len(COLLECTION))
assert any(t["tag"]=="v29-live-tiles" for t in data)
if "--fixed" in sys.argv: sys.exit(0)
pair(["agent28-bias","agent29-tiles"],True)
assert process("agent29-tiles")[1]["sha256"]==process(live[0])[1]["sha256"]
assert audit("cache","agent29-tiles")[2]
assert "BF16 Tensor Core draft" in (r/"agent29.html").read_text(encoding="utf-8")
print("Verified BF16 sweeps, probe, profiler, target output, latency records and matching agent history")
