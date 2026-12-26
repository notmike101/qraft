"""Check archived 150K and long-agent results before publishing the comparison."""
from pathlib import Path
import json
import re
import sys

from reports16 import dashboard,session
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from compare16 import process
from compare19 import check
from progress150 import COLLECTION, collect

if not __debug__:
    raise RuntimeError("enable assertions")
root = Path("results")
fixed = "v19-live-gate"
latest = ["v4-"+fixed+"-"+x for x in "ab"]
check(["v4-v18-live-width-"+x for x in "ab"]+latest)
dashboard(root/(fixed+".html"))
dashboard(root/"progress150.html")
page=(root/"progress150.html").read_text(encoding="utf-8")
data=json.loads(page.split("const data=",1)[1].split(", goal=",1)[0])
assert data==collect(len(COLLECTION)) and fixed in [d["tag"] for d in data]
if "--fixed" in sys.argv:
    sys.exit(0)
assert len({process(k)[1]["sha256"] for k in latest+["agent19-gate","v19-gate","v19-base"]})==1
check(["agent18-width","agent19-gate"],True)
session("agent19-gate")
assert (root/"agent19-gate/review.txt").read_bytes()==(root/"agent18-width/review.txt").read_bytes()
dashboard(root/"agent19.html",True)
for name in ("GATE150.md","AGENT_BENCH.md"):
    for link in re.findall(r"\]\(([^)]+)\)",Path(name).read_text(encoding="utf-8")):
        assert Path(link).is_file(),link
print("v19 dashboard, labels, generation, rollback counts, agent outputs and local links verified")
