"""Check all published v18 numbers against unprofiled local evidence."""
from pathlib import Path
import json
import re
import sys
from reports16 import dashboard, session

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from compare16 import process, signatures
from compare18 import compare
from progress150 import collect, COLLECTION
from release_case import feedback

if not __debug__:
    raise RuntimeError("enable assertions")

p = Path("results")
tag = "v18-live-width"
labels = [f"v4-{version}-{trial}" for version in ("v17-live-split",tag) for trial in "ab"]
compare(labels)
ref, _ = process(labels[0])
current, meta = process(labels[2])
assert signatures(ref,("sweep_space=","expert_cache ","relocate ")) == signatures(
    current,("sweep_space=","expert_cache ","relocate "))
assert meta["sha256"] == process("v18-stage-marg")[1]["sha256"]


def candidate(label):
    folder, run = process(label)
    args = run["args"]
    assert run["sha256"] == meta["sha256"]
    for option in ("--draft-workspace","--host-six","--group-draft","--split-fill"):
        assert args.count(option)==1
    assert args[args.index("--width-ms")+1]=="9.9,12.0,14.1,15.8,19.8,23.6"
    assert args[args.index("--marginal-rate")+1]=="225"
    assert len(signatures(folder,"widths_123468 ")) == len(signatures(folder,"run="))


for label in labels[2:]:
    candidate(label)
dashboard(p/(tag+".html"))
dashboard(p/"progress150.html")
page = (p/"progress150.html").read_text(encoding="utf-8")
data = json.loads(page.split("const data=",1)[1].split(", goal=",1)[0])
assert data == collect(len(COLLECTION)) and any(r["tag"]==tag for r in data)
if "--fixed" in sys.argv:
    sys.exit(0)

compare(["agent17-split","agent18-width"],True)
for label in ("agent18-width","agent18-release"):
    candidate(label)
    session(label)
    assert all(len(signatures(p/label,k))==4 for k in ("agent_done=","kv_misses=","bank_steps="))
assert (p/"agent17-split/review.txt").read_bytes()==(p/"agent18-width/review.txt").read_bytes()
for i, saved in enumerate(json.loads((p/"agent18-release/checks.json").read_text(encoding="utf-8"))):
    result, message = feedback(i,(p/"agent18-release"/f"answer-{i}.txt").read_text(encoding="utf-8"))
    saved.pop("tool_ms",None)
    assert result==saved
    if message is not None:
        assert message==(p/"agent18-release-inputs"/f"turn-{i+1}.txt").read_text(encoding="utf-8")
dashboard(p/"agent18.html",True)
dashboard(p/"agent-tasks.html")
for path in ("WIDTH150.md","AGENT_BENCH.md"):
    for link in re.findall(r"\]\(([^)]+)\)",Path(path).read_text(encoding="utf-8")):
        assert Path(link).is_file(),link
    print("links checked",path)
