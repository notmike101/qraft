"""Tool adapter checks with an independent oracle from pip's vendored packaging."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))

from pip._vendor.packaging.utils import canonicalize_name
from pip._vendor.packaging.version import Version
from wheels_case import EXTRA, PINS, ROWS, TASKS, feedback


def check():
    # Use only the fixture here. The harness never evaluates the model's Python.
    edits = {"mirror/order.py":"Version(raw)", "mirror/keys.py":"canonicalize_name(name)"}
    groups = {}
    for key,name,raw,yanked in ROWS:
        v = Version(raw)
        if not (v.is_prerelease or yanked):
            groups.setdefault(canonicalize_name(name), []).append((v,key))
    matrix = {name:max(items)[1] for name,items in groups.items()}

    def pins(rows):
        result = {}
        for pin,(package,requested) in PINS.items():
            matched = [(yanked,key) for key,name,raw,yanked in rows if
                       canonicalize_name(name)==canonicalize_name(package) and Version(raw)==Version(requested)]
            result[pin] = min(matched)[1] if matched else None
        return result

    replies = [{"tool":"inspect_candidates","class":"CandidateEvaluator","filter":"get_applicable_candidates",
                "key":"_sort_key"}, edits, matrix, pins(ROWS), pins(ROWS+EXTRA)]
    for i,valid in enumerate(replies):
        for answer in (json.dumps(valid), "```json\n"+json.dumps(valid)+"\n```"):
            state,tool = feedback(i,answer)
            assert state==dict(passed=True,task=TASKS[i]) and tool
        for invalid in ('{}', '[]', '{', json.dumps({**valid,"unused":True}),
                        '{"bad":null,"bad":null}', 'null', 'free text'):
            assert not feedback(i,invalid)[0]["passed"]
    for expr in ("Version(name)", "raw", "__import__('os')", "Version(raw) # extra", "Version(raw, x)",
                 "Version(raw).public", "Version(raw); run()", "Version("+" "*100+"raw)", 1):
        assert not feedback(1,json.dumps({**edits,"mirror/order.py":expr}))[0]["passed"]
    assert not feedback(1,'{"mirror/order.py": "raw",'+json.dumps(edits)[1:])[0]["passed"]
    assert not feedback(4,json.dumps(pins(ROWS)))[0]["passed"]
    assert not feedback(3,json.dumps(pins(ROWS+EXTRA)))[0]["passed"]
    assert not feedback(5,"done")[0]["passed"]
    print("Wheel mirror tool fixtures passed")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    check()
