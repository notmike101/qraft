"""Validate SQL task and reproduce every live feedback message."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from transfers_case import check,feedback,totals,rows,TABLE

if not __debug__:
    raise RuntimeError("enable assertions")
cols=",".join(f"coalesce(sum(case when copyKind={i} then bytes end),0)" for i in (1,2))
overall=f"SELECT {cols} FROM {TABLE}"
streams=f"SELECT streamId,{cols} FROM {TABLE} GROUP BY streamId ORDER BY streamId"
if not Path("profiles/v28-bias32.sqlite").is_file():
    if len(sys.argv)>1: raise FileNotFoundError("v28-bias32.sqlite")
    print("Local capture missing. Skipping the archived SQL case.")
    sys.exit(0)
assert totals(rows(),False)==[(43876,296096)]
assert check(overall,False)["passed"] and check(streams,True)["passed"]
assert check("```sql\n"+streams+";\n```",True)["passed"]
assert "local only" in check(streams.replace(" GROUP"," WHERE copyKind IN (1,2) GROUP"),True)["failures"]
assert "empty" in check(f"SELECT SUM(bytes),0 FROM {TABLE}",False)["failures"]
for invalid in ("SELECT * FROM sqlite_master", "SELECT randomblob(8192)", "select 3;select 4",
                "select 3; drop table "+TABLE,"select 1 from (select 1)", "update a set b=1"):
    assert "error" in check(invalid,False)
assert feedback(3,"43,876 296096 885554944 profile expert\n```sql\n"+streams+"\n```")[0]["passed"]
for label in sys.argv[1:]:
    folder=Path("results")/label
    inputs=folder.with_name(label+"-inputs")
    checks=json.loads((folder/"checks.json").read_text())
    assert len(checks)==4
    for i,check in enumerate(checks):
        answer=(folder/f"answer-{i}.txt").read_text(encoding="utf-8")
        verdict,reply=feedback(i,answer)
        check.pop("tool_ms",None)
        assert json.loads(json.dumps(verdict))==check
        if i<3:
            assert reply==(inputs/f"turn-{i+1}.txt").read_text(encoding="utf-8")
        print(label,i,verdict)
print("Trace query checks passed")
