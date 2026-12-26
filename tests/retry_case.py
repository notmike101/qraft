"""Check the live tool state machine and replay previous results without a GPU."""
import json
from pathlib import Path
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from retry_case import CASES,START,feedback,merge,run

if not __debug__:
    raise RuntimeError("enable assertions")
for patch in ({"attempts":True},{"statuses":[502,502]}, {"unknown":False},
              {"methods":"GET"},{"retry_after":1},{"base_ms":-1},{"methods":["BAD"]}):
    try:
        merge(START,patch)
    except ValueError:
        continue
    raise AssertionError(patch)

with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    a,_=feedback(0,'{"test":"staging"}',root)
    assert not a["passed"] and len(a["tests"])==8
    assert a["tests"][2]["observed"]==(201,[500])
    b,_=feedback(1,'{"read":"runner/retry.json"}',root)
    assert b["body"]==START
    c,msg=feedback(2,'{"patch":{"methods":["GET"],"attempts":3,"statuses":[502,503,429],"retry_after":true}}',root)
    assert c["passed"] and "HEAD" in msg
    mid,_=feedback(3,'{"test":"all"}',root)
    assert [t["case"] for t in mid["tests"] if not t["passed"]]==["probe","probe_502"]
    e,_=feedback(4,'{"patch":{"methods":["GET","HEAD"]}}',root)
    assert e["passed"]
    final,_=feedback(5,"POST HEAD Retry-After 3",root)
    assert final["verified"] and final["reproduced"] and final["edits"]==2
    assert all(run(final["policy"],c)["passed"] for c in CASES)
    for malformed in ("oops","[]",'{"patch":[]}', '{"read":"local"}','{"test":"bogus"}'):
        assert not feedback(0,malformed,root)[0]["passed"]

    example='```json\n{"read":"client.py"}\n```'
    assert not feedback(0,example,root)[0]["passed"]
    (root/"accept-fence.txt").touch()
    assert feedback(0,example,root)[0]["unwrapped"]
    for invalid in (example+example,"prefix "+example,example+" suffix",example.replace("json","python")):
        assert not feedback(0,invalid,root)[0]["passed"]

for label in sys.argv[1:]:
    folder=Path("results")/label
    inputs=folder.with_name(label+"-inputs")
    checks=json.loads((folder/"checks.json").read_text())
    assert len(checks)==6
    with tempfile.TemporaryDirectory() as d:
        if (inputs/"accept-fence.txt").exists():
            (Path(d)/"accept-fence.txt").touch()
        for i,check in enumerate(checks):
            answer=(folder/f"answer-{i}.txt").read_text(encoding="utf-8")
            verdict,reply=feedback(i,answer,Path(d))
            check.pop("tool_ms",None)
            assert json.loads(json.dumps(verdict))==check
            if i<5:
                assert reply==(inputs/f"turn-{i+1}.txt").read_text(encoding="utf-8")
        assert json.loads((inputs/"retry.json").read_text())==json.loads((Path(d)/"retry.json").read_text())
    print(label,verdict)
print("Retry policy checks passed")
