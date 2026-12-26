"""Check archived 150K and long-agent results before publishing the comparison."""
from pathlib import Path
import json
import re
import sys

from reports16 import dashboard,session
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from compare16 import process
from compare21 import pair as check
from progress150 import COLLECTION, collect

if not __debug__:
    raise RuntimeError("enable assertions")
root = Path("results")
fixed = "v21-live-pair"
latest = ["v4-"+fixed+"-"+x for x in "ab"]
check(["v4-v20-live-joint-"+x for x in "ab"]+latest)
dashboard(root/(fixed+".html"))
dashboard(root/"progress150.html")
page=(root/"progress150.html").read_text(encoding="utf-8")
data=json.loads(page.split("const data=",1)[1].split(", goal=",1)[0])
assert data==collect(len(COLLECTION)) and fixed in [d["tag"] for d in data]
if "--fixed" in sys.argv:
    sys.exit(0)
assert len({process(k)[1]["sha256"] for k in latest+["agent21-pair","v21-pair","v21-ref"]})==1
check(["agent20-joint","agent21-pair"],True)
session("agent21-pair")
assert (root/"agent21-pair/review.txt").read_bytes()==(root/"agent20-joint/review.txt").read_bytes()
dashboard(root/"agent21.html",True)
for name in ("SCALAR150.md","AGENT_BENCH.md"):
    for link in re.findall(r"\]\(([^)]+)\)",Path(name).read_text(encoding="utf-8")):
        assert Path(link).is_file(),link
log=(root/"v21-single-overlap-rollback.log").read_text(encoding="utf-8-sig")
assert "exact cases=29 state_bytes=66181120 divergent_logits=7201280" in log
assert "verified forced loads=29966 plane comparisons=89898" in log
dashboard(root/"protection21.html")
session("agent21-keep16")
for label in ("agent21-pair","agent21-keep16"):
    assert (root/label/"review.txt").read_bytes()==(root/"agent20-joint/review.txt").read_bytes()
assert "Matched executable" in (root/"v21-protection.txt").read_text(encoding="utf-8-sig")
assert "Exact match for all 160" in (root/"v21-demand.txt").read_text(encoding="utf-8-sig")
print("v21 dashboard, labels, generation, rollback counts, agent outputs and local links verified")
