"""Check archived 150K and long-agent results before publishing the comparison."""
from pathlib import Path
import hashlib
import json
import re
import sys

from reports16 import Audit,dashboard,session
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from compare16 import process
from compare20 import compare as check
from progress150 import COLLECTION, collect

if not __debug__:
    raise RuntimeError("enable assertions")
root = Path("results")
fixed = "v20-live-joint"
latest = ["v4-"+fixed+"-"+x for x in "ab"]
check(["v4-v19-live-gate-"+x for x in "ab"]+latest)
dashboard(root/(fixed+".html"))
dashboard(root/"progress150.html")
page=(root/"progress150.html").read_text(encoding="utf-8")
data=json.loads(page.split("const data=",1)[1].split(", goal=",1)[0])
assert data==collect(len(COLLECTION)) and fixed in [d["tag"] for d in data]
if "--fixed" in sys.argv:
    sys.exit(0)
assert len({process(k)[1]["sha256"] for k in latest+["agent20-joint","v20-joint","v20-base"]})==1
check(["agent19-gate","agent20-joint"],True)
session("agent20-joint")
assert (root/"agent20-joint/review.txt").read_bytes()==(root/"agent19-gate/review.txt").read_bytes()
dashboard(root/"agent20.html",True)
if "--cache" in sys.argv:
    sys.exit(0)
from import_case import feedback
runs=["agent20-invoices-long","agent20-joint","agent18-release","agent15-async-a","agent15-report-b"]
combined=root/"agent20-tasks.html"
dashboard(combined)
html=combined.read_text(encoding="utf-8")
audit=Audit()
audit.feed(html)
assert audit.counts["article"]==audit.counts["button"]==len(runs)
assert audit.counts["details"]==4*len(runs)
assert audit.counts["tr"]==5*len(runs)
for run in runs:
    session(run)
    assert html.count(f'id="run-{run}"')==1
    for t in json.loads((root/run/"agent.json").read_text())["turns"]:
        assert f">{t['last_ms']/1000:.3f} s</td>" in html
        assert f">{t['max_gap_ms']:.1f} ms</td>" in html
new=root/runs[0]
assert process(new.name)[1]["sha256"]==hashlib.sha256(Path("build/long20/spec150.exe").read_bytes()).hexdigest()
prompt=root/(new.name+"-inputs")
assert (prompt/"case.txt").read_text()=="invoices"
meta=json.loads((new/"agent.json").read_text())
assert meta["input_tokens"]>220000 and meta["turns"][-1]["occupied"]<=meta["cap"]<=262144
checks=json.loads((new/"checks.json").read_text())
assert len(checks)==4
for i,row in enumerate(checks):
    verdict,msg=feedback(i,(new/f"answer-{i}.txt").read_text(encoding="utf-8"))
    assert {k:v for k,v in row.items() if k!="tool_ms"}==verdict
    if i<3:
        assert (prompt/f"turn-{i+1}.txt").read_text(encoding="utf-8")==msg
# Preserve the live format failure. Independently test only the proposed header.
from agent_cases import code
plain=code((new/"answer-1.txt").read_text(encoding="utf-8")).splitlines()[0]
audit_header=feedback(1,plain)[0]
assert not checks[1]["passed"] and audit_header["passed"] and checks[2]["passed"]
print("Separate header check",plain,audit_header)
for f in (root/"agent20-invoices-count-inputs").iterdir():
    assert f.read_bytes()==(prompt/f.name).read_bytes()
if "--first-only" in sys.argv:
    sys.exit(0)
from compare19 import check as exact
exact(["agent20-invoices-long","agent20-invoices-tiles"],True,"--static-q8","tiles")
session("agent20-invoices-tiles")
dashboard(root/"agent20-import.html")
for name in ("JOINT150.md","AGENT_BENCH.md"):
    for link in re.findall(r"\]\(([^)]+)\)",Path(name).read_text(encoding="utf-8")):
        assert Path(link).is_file(),link
print("v20 dashboard, labels, generation, rollback counts, agent outputs and local links verified")
