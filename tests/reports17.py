"""Recompute published timing and check matching inputs on the split-fill trials."""
from pathlib import Path
import json
import re
import sys
from reports16 import dashboard,session
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from compare16 import process,signatures,agent
from compare17 import compare
from progress150 import collect,COLLECTION

if not __debug__:
    raise RuntimeError("enable assertions")
p=Path("results")
fixed="v17-live-split"
groups={key:[f"v4-{tag}-{i}" for i in "ab"] for tag,key in (("v16-group","control"),(fixed,"split"))}
compare(groups,True)
before,_=process(groups["control"][0])
after,meta=process(groups["split"][0])
assert "--split-fill" in meta["args"] and "--host-six" in meta["args"]
assert [x for x in meta["args"][1:] if x not in ("--split-fill","--host-six")]==process(groups["control"][0])[1]["args"][1:]
dashboard(p/(fixed+".html"))
dashboard(p/"progress150.html")
published=json.loads((p/"progress150.html").read_text(encoding="utf-8").split("const data=",1)[1].split(", goal=",1)[0])
assert published==collect(len(COLLECTION)) and fixed in [row["tag"] for row in published]
assert all((p/row["url"]).is_file() for row in published)
print("checked embedded timings and links",len(published),"builds")
if "--fixed" in sys.argv:
    sys.exit(0)
labels=["agent15-cache-b","agent16-window","agent17-split"]
agent(labels)
for label in labels:
    session(label)
before,original=process(labels[1])
after,candidate=process(labels[2])
for label,rec in zip(labels[1:],[original,candidate]):
    assert "--window-kv" in rec["args"] and "--known-input" in rec["args"]
    assert "--group-draft" in rec["args"]
    assert len(signatures(p/label,"kv_misses="))==4
    assert len(signatures(p/label,"bank_steps="))==4
    assert (p/label/"review.txt").read_bytes()==(p/labels[0]/"review.txt").read_bytes()
def options(rec):
    opts=rec["args"][1:]
    opts[opts.index("--agent-session")+1]="history"
    return [x for x in opts if x not in ("--host-six","--split-fill")]
assert options(original)==options(candidate)
assert "--host-six" in candidate["args"] and "--split-fill" in candidate["args"]
assert candidate["sha256"]==meta["sha256"]
keys=("kv_misses=","expert_cache ","sweep_space=","bank_steps=","relocate ")
assert signatures(before,keys)==signatures(after,keys)
dashboard(p/"agent17.html",True)
for link in re.findall(r"\]\(([^)]+)\)",Path("TRANSFER150.md").read_text(encoding="utf-8")):
    assert Path(link).is_file(),link
print("Fixed test and live replay reports checked")
