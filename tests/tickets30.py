"""Exercise the read-only tools and replay every feedback message."""
from pathlib import Path
import json
import sys

sys.path.insert(0,"tools")
from tickets30 import ledger, rollout, feedback, PRIOR, unfence

SQL="""WITH latest AS (
 SELECT *,ROW_NUMBER() OVER(PARTITION BY account,ref ORDER BY rev DESC) AS rn
 FROM invoices WHERE status<>'pending')
 SELECT account,SUM(cents) FROM latest WHERE rn=1 AND status='posted'
 GROUP BY account ORDER BY account"""
CODE="""def ready(rows):
    count = 0
    n = 0
    ms = 0
    for r in rows:
        if not r.get("eos") or not r.get("tokens") or not r.get("ms"):
            return False
        if r['tokens'] < 2 or r['ms'] <= 0 or (r['tokens']-1)*1000/r['ms'] < 300:
            return False
        n += r['tokens']-1
        ms += r['ms']
        count += 1
    return count == 12 and 1000*n/ms >= 305.351"""

def audit(name):
    folder=Path("results")/name
    root=Path("results")/(name+"-inputs")
    case=(root/"case.txt").read_text()
    checks=json.loads((folder/"checks.json").read_text(encoding="utf-8"))
    assert len(checks)==6
    assert len(list(root.glob("action-*.txt")))==(14 if case=="ledger" else 19)
    prior=PRIOR[case][0]
    for i in range(4):
        start=len(list((Path("results")/(prior+"-inputs")).glob("action-*.txt")))
        assert (root/f"action-{start+i}.txt").read_bytes()==(Path("results")/prior/f"answer-{i}.txt").read_bytes()
    for i,expected in enumerate(checks):
        actual,message=feedback(case,i,(folder/f"answer-{i}.txt").read_text(encoding="utf-8"),root)
        expected.pop("tool_ms",None)
        assert actual==expected,(actual,expected)
        if i<5:
            assert message==(root/f"turn-{i+1}.txt").read_text(encoding="utf-8")
    if name=="agent30-ledger-live":
        sql=unfence((folder/"answer-4.txt").read_text(encoding="utf-8"))
        try:
            ledger(sql,True,allow_count=True)
        except ValueError as e:
            assert str(e)=="pending expected [('t', 79)], got [('t', 17), ('x', 0)]"
            print("Offline replay with COUNT",e)
        else:
            raise AssertionError("unexpected SQL result")
    print(name,"verified replay")

if __name__=="__main__":
    if not __debug__: raise RuntimeError("enable assertions")
    assert ledger(SQL,True)==9
    assert rollout(CODE,True)==19
    for case,patch in [("ledger",SQL),("rollout",CODE)]:
        assert feedback(case,3,patch,None)[0]["passed"]
    for case,patch in [("ledger","SELECT account,SUM(cents) FROM invoices GROUP BY account"),
                       ("ledger","SELECT * FROM sqlite_master"),("ledger","SELECT randomblob(5000000)"),
                       ("ledger",SQL.replace("WHERE status<>'pending'","")),
                       ("rollout",CODE.replace("305.351","300")),("rollout",CODE.replace("count == 12","count > 0")),
                       ("rollout","def ready(rows): return True")]:
        assert not feedback(case,3,patch,None)[0]["passed"]
    for name in sys.argv[1:]:
        audit(name)
    print("Ticket tests passed")
