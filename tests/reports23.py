"""Check archived 150K and long-agent results before publishing the comparison."""
from pathlib import Path
import json
import re
import sys

from reports16 import Audit,dashboard,session
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from compare16 import process
from compare23 import pair as check
from progress150 import COLLECTION, collect

if not __debug__:
    raise RuntimeError("enable assertions")
root = Path("results")
fixed = "v23-live-inter"
latest = ["v4-"+fixed+"-"+x for x in "ab"]
check(["v4-v22-live-pages-"+x for x in "ab"]+latest)
dashboard(root/(fixed+".html"))
dashboard(root/"progress150.html")
page=(root/"progress150.html").read_text(encoding="utf-8")
data=json.loads(page.split("const data=",1)[1].split(", goal=",1)[0])
assert data==collect(len(COLLECTION)) and fixed in [d["tag"] for d in data]
if "--fixed" in sys.argv:
    sys.exit(0)
from compare23 import trace
from prompt23 import read
from gates19 import read as read_tiles
from suite22 import audit

trace()
for mode in ("gate","down"):
    times,layers=read_tiles(root/f"v23-{mode}.log")
    assert len(times)==280
for trial in "ab":
    read(root/f"v23-prompt-{trial}.log")
for build in ("v23-interleave-gate","v23-final"):
    log=(root/(build+"-rollback.log")).read_text(encoding="utf-8-sig")
    assert "exact cases=29 state_bytes=66181120 divergent_logits=7201280" in log
    assert "verified forced loads=29966 plane comparisons=89898" in log
saved=["v23-"+k for k in ("ref","inter","inter2","ref2")]
check(saved)
assert len({process(k)[1]["sha256"] for k in saved})==1
assert len({process(k)[1]["sha256"] for k in latest+["agent23-inter"]})==1
check(["agent22-pages","agent23-inter"],True)
assert audit("cache","agent23-inter")[2]
assert (root/"agent23-inter/review.txt").read_bytes()==(root/"agent22-pages/review.txt").read_bytes()
session("agent23-inter")
dashboard(root/"agent23.html",True)
for name in ("SHARED150.md","AGENT_BENCH.md"):
    for link in re.findall(r"\]\(([^)]+)\)",Path(name).read_text(encoding="utf-8")):
        assert Path(link).is_file(),link
print("v23 timings, selector settings, profiles, rollback, agent session, outputs and links verified")
