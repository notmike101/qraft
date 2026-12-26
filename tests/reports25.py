"""Validate the multi-row profiling and live benchmark artifacts offline."""
from pathlib import Path
import json
import re
import sys

from reports16 import Audit, dashboard, session
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from compare25 import live, saved, pair, traces, tiles
from compare16 import process, signatures
from progress150 import COLLECTION, collect
from suite22 import audit

if not __debug__:
    raise RuntimeError("enable assertions")

r=Path("results")
pair(saved)
assert len({process(k)[1]["sha256"] for k in saved})==1
tiles()
traces()
counters=Path("profiles/v25-rows.txt").read_text(encoding="utf-8-sig")
assert counters.count("void rowDown<13, 128, 5, 2, 3, 4, 0>")==3
sample=Path("profiles/v25-rows.log").read_text(encoding="utf-8-sig")
assert sample.count("18 passes")==3
assert all(f"exact width={b} logits=5959680" in sample for b in (1,2,3,4,6,8))
rollback=(r/"v25-verified-rollback.log").read_text(encoding="utf-8-sig")
assert "exact cases=29 state_bytes=66181120 divergent_logits=7201280" in rollback
assert "verified forced loads=29966 plane comparisons=89898" in rollback
print("Verified GPU traces, exact projections and rollback")
if "--pilot" in sys.argv: sys.exit(0)

pair(["v4-v23-live-inter-"+c for c in "ab"]+live)
assert len({process(k)[1]["sha256"] for k in saved+live})==1
for label in live:
    folder,meta=process(label)
    args=meta["args"]
    assert "--fresh" in args and "--multi-row" in args
    assert not set(args)&{"--profile","--skip-uncertain","--audit-draws","--audit-experts"}
    assert args[args.index("--vocab")+1]=="65536"
    assert len(signatures(folder,"cached=0 evaluated=150000"))==1
    assert len(signatures(folder,"cached=150000 evaluated=0"))==5

dashboard(r/"v25-live-multi.html")
dashboard(r/"progress150.html")
page=(r/"progress150.html").read_text(encoding="utf-8")
data=json.loads(page.split("const data=",1)[1].split(", goal=",1)[0])
assert data==collect(len(COLLECTION))
assert "v25-live-multi" in {d["tag"] for d in data}
if "--fixed" in sys.argv: sys.exit(0)

case="agent25-multi"
pair(["agent23-inter",case],True)
assert process(case)[1]["sha256"]==process(live[0])[1]["sha256"]
assert audit("cache",case)[2]
assert (r/case/"review.txt").read_bytes()==(r/"agent23-inter/review.txt").read_bytes()
session(case)
combined="agent25-multi-skip"
pair(["agent24-skip",combined],True)
assert process(combined)[1]["sha256"]==process(live[0])[1]["sha256"]
assert audit("cache",combined)[2]
assert (r/combined/"review.txt").read_bytes()==(r/case/"review.txt").read_bytes()
session(combined)
dashboard(r/"agent25.html")
viewer=Audit()
viewer.feed((r/"agent25.html").read_text(encoding="utf-8"))
assert viewer.counts["article"]==4 and viewer.counts["details"]==16
for name in ("ROWS150.md","AGENT_BENCH.md"):
    for link in re.findall(r"\]\(([^)]+)\)",Path(name).read_text(encoding="utf-8")):
        assert Path(link).is_file(),link
print("Verified matched saved, fresh and agent sessions, history and report links")
