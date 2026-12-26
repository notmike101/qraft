"""Check archived 150K and long-agent results before publishing the comparison."""
from pathlib import Path
import json
import re
import sys

from reports16 import Audit,dashboard,session
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from compare16 import process
from compare22 import pair as check
from progress150 import COLLECTION, collect

if not __debug__:
    raise RuntimeError("enable assertions")
root = Path("results")
fixed = "v22-live-pages"
latest = ["v4-"+fixed+"-"+x for x in "ab"]
check(["v4-v21-live-pair-"+x for x in "ab"]+latest)
dashboard(root/(fixed+".html"))
dashboard(root/"progress150.html")
page=(root/"progress150.html").read_text(encoding="utf-8")
data=json.loads(page.split("const data=",1)[1].split(", goal=",1)[0])
assert data==collect(len(COLLECTION)) and fixed in [d["tag"] for d in data]
if "--fixed" in sys.argv:
    sys.exit(0)
from suite22 import CASES,collect as audit_suite
from compare22 import trace

trace()
log=(root/"v22-page-filter-rollback.log").read_text(encoding="utf-8-sig")
assert "exact cases=29 state_bytes=66181120 divergent_logits=7201280" in log
assert "verified forced loads=29966 plane comparisons=89898" in log
runs={case:val[0] for case,val in CASES.items()}
labels=latest+list(runs.values())+["agent22-pages16","v22-pages","v22-ref"]
assert len({process(k)[1]["sha256"] for k in labels})==1
for ref,tag in (("agent21-pair","agent22-pages"),("agent21-keep16","agent22-pages16")):
    check([ref,tag],True)
    assert (root/tag/"review.txt").read_bytes()==(root/ref/"review.txt").read_bytes()
assert "Matched executable" in (root/"v22-protection.txt").read_text(encoding="utf-8-sig")
for run in list(runs.values())+["agent22-pages16"]:
    session(run)
audit_suite(runs)
dashboard(root/"agent22.html",True)
dashboard(root/"protection22.html")
dashboard(root/"agent22-tasks.html")
html=(root/"agent22-tasks.html").read_text(encoding="utf-8")
audit=Audit()
audit.feed(html)
assert [audit.counts[k] for k in ("article","tr","details")]==[6,30,24]
assert "Could not test this header" in html and "Reopened finance ticket" in html
for run in runs.values():
    assert html.count(f'id="run-{run}"')==1
    for t in json.loads((root/run/"agent.json").read_text())["turns"]:
        assert f">{t['last_ms']/1000:.3f} s</td>" in html
        assert f">{t['max_gap_ms']:.1f} ms</td>" in html
for name in ("PAGES150.md","AGENT_BENCH.md"):
    for link in re.findall(r"\]\(([^)]+)\)",Path(name).read_text(encoding="utf-8")):
        assert Path(link).is_file(),link
print("v22 archived streams, rollback, live checks, six session dashboard and local links verified")
