"""CPU-only tests for agent fixtures and scoring. Run from the project root."""
import asyncio
from contextlib import chdir
import tempfile
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from agent15 import reuse
from agent_cases import check_report, exercise, read_request, recognized_patch, report, service_feedback


class AgentChecks(unittest.TestCase):
    def test_replay_excludes_continuations(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            original = Path("results/sample-inputs")
            original.mkdir(parents=True)
            (original/"manifest.json").write_text(json.dumps([dict(group=0,path="src/main.cu")]))
            for name in ("turn-0", "turn-1", "action-0", "result-0", "answer-0"):
                (original/f"{name}.txt").write_text(name)
            (original/"case.txt").write_text("report")
            reuse(Path("copy"),"sample","report")
            self.assertEqual({p.name for p in Path("copy").iterdir()},
                             {"turn-0.txt","action-0.txt","result-0.txt","manifest.json","case.txt"})
            with self.assertRaises(ValueError):
                reuse(Path("mismatch"),"sample","cache")

    def test_pytest_incident(self):
        from pytest_case import feedback

        inspect = {"tool":"inspect_reports", "producer":"call_and_report", "hook":"pytest_runtest_logreport"}
        self.assertTrue(feedback(0,json.dumps(inspect))[0]["passed"])
        edits = {"ci/phases.py":"when in ('setup', 'call', 'teardown')","ci/status.py":"outcome == 'failed'"}
        self.assertTrue(feedback(1,json.dumps(edits))[0]["passed"])
        self.assertTrue(feedback(1,json.dumps({**edits, "ci/phases.py":"True"}))[0]["passed"])
        for invalid in ("outcome != 'passed'", "broken(outcome)", "unknown == 'failed'",
                        "outcome in ['failed', 0]", "outcome in (1/0,)", "outcome == 'failed' #\x00"):
            self.assertFalse(feedback(1,json.dumps({**edits,"ci/status.py":invalid}))[0]["passed"])
        fixture = {k:dict(ms=n,failed=bad) for k,n,bad in [
            ("test_export",221,True),("test_import",71,True),
            ("test_parse",60,True),("test_skip",8,False)]}
        self.assertTrue(feedback(2,json.dumps(fixture))[0]["passed"])
        fixture["test_skip"]["failed"] = 0
        self.assertFalse(feedback(2,json.dumps(fixture))[0]["passed"])
        for malformed in ("", "null", "[]", "not JSON", '{"a":1,"a":2}'):
            for i in range(4):
                self.assertFalse(feedback(i,malformed)[0]["passed"])

    def test_archive(self):
        from archive_case import feedback, pack, parse, START
        from agent15 import prepare
        self.assertFalse(pack(START,False)["passed"])
        config={"include":["report.json","logs/**/*.log"],"exclude":["**/private/**","**/scratch/**"]}
        self.assertTrue(feedback(0,json.dumps(config))[0]["passed"])
        self.assertFalse(feedback(1,json.dumps(config))[0]["passed"])
        config["include"].append("logs/**/*.log.1")
        self.assertTrue(feedback(2,json.dumps(config))[0]["passed"])
        config["exclude"].pop(0)
        result,msg=feedback(2,json.dumps(config))
        self.assertIn("logs/service/private/raw/payment.log",result["unexpected"])
        self.assertIn("private",msg)
        config["case_sensitive"]=True
        rejected,msg=feedback(2,json.dumps(config),preview=True)
        self.assertFalse(rejected["passed"])
        self.assertIn("case_sensitive",msg)
        self.assertIn("logs/service/private/raw/payment.log",msg)
        self.assertNotIn("case_sensitive",rejected["profile"])
        for bad in ('{}','{"include":[],"include":[],"exclude":[]}',"bad",
                    '{"include":["../test"],"exclude":[]}', '{"include":[1],"exclude":[]}'):
            with self.assertRaises(ValueError):
                parse(bad)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"sample"
            prepare(root,"archive",True)
            self.assertIn("private",(root/"turn-0.txt").read_text())
            self.assertNotIn("private",(root/"result-0.txt").read_text().split("User follow-up")[-1])

    def test_reopen(self):
        from reopen_case import feedback
        from agent15 import prepare
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"sample"
            prepare(root,"reopen",True)
            self.assertEqual((root/"action-4.txt").read_bytes(),Path("results/agent20-invoices-long/answer-3.txt").read_bytes())
            self.assertIn("Could not test",(root/"result-2.txt").read_text())
        line='with open(path, encoding="utf-8-sig", newline="") as stream:'
        self.assertTrue(feedback(1,line)[0]["passed"])
        for bad in (line+"\n    pass",line.replace("-sig",""),line.replace("open","exec")):
            self.assertFalse(feedback(1,bad)[0]["passed"])
        for key in "ABCD":
            result,_=feedback(2,json.dumps(dict(tool="try_guard",option=key)))
            self.assertEqual(result["passed"],key=="B")
        self.assertFalse(feedback(2,'{"tool":"delete"}')[0]["passed"])
        self.assertFalse(feedback(3,"Both passed.")[0]["passed"])

    def test_read(self):
        request = dict(tool="read",path="tools/spec_report.py",symbol="pooled")
        self.assertTrue(read_request(json.dumps(request),request))
        self.assertFalse(read_request("garbage",request))
        check, text = report(0,'{"path":"../../other"}')
        self.assertFalse(check["passed"])
        self.assertIn("Invalid tool",text)
        self.assertIn("ZeroDivisionError",text)

    def test_report(self):
        text = """def pooled(rows):
    t = n = 0
    for r in rows:
        v = r.get('visible') or 0
        m = r.get('ms') or 0
        if v < 2 or m <= 0:
            continue
        n += v-1
        t += m
    return n*1000/t if t else 0"""
        self.assertTrue(check_report(text,True)["passed"])
        guarded = text.replace("        v =", "        if 'ms' not in r or 'visible' not in r:\n            continue\n        v =")
        self.assertTrue(check_report(guarded,True)["passed"])
        self.assertFalse(check_report(text.replace("v-1","v"),True)["passed"])
        self.assertFalse(check_report(text.replace("t += m","t += 1"),False)["passed"])
        self.assertFalse(check_report("def pooled(rows):\n return open('data')",False)["passed"])

    def test_async(self):
        for case in ["two_waiters","disconnect","clean_shutdown","single_client"]:
            self.assertEqual(asyncio.run(exercise(False,case))["passed"],case in ("clean_shutdown","single_client"))
            self.assertTrue(asyncio.run(exercise(True,case))["passed"])
        self.assertFalse(service_feedback(0,'{"tool":"test","case":"single_client"}',None)[0]["passed"])
        self.assertTrue(service_feedback(0,'{"tool":"test","case":"two_waiters"}',None)[0]["passed"])

    def test_release_review(self):
        from release_case import feedback, check_seconds
        request = dict(tool="read_tables",runs=["agent15-cache-b","agent17-split"],file="turns.csv")
        self.assertTrue(feedback(0,json.dumps(request))[0]["passed"])
        request["file"] = "../invalid"
        self.assertFalse(feedback(0,json.dumps(request))[0]["passed"])
        self.assertTrue(feedback(1,'{"old_s":32.12,"new_s":27.40,"saved_s":4.72}')[0]["passed"])
        self.assertFalse(feedback(1,'{}')[0]["passed"])
        good = """def followup_seconds(rows):
    elapsed = 0
    for row in rows:
        if row["turn"] > 0:
            elapsed += row["last_ms"]
    return elapsed/1000"""
        self.assertTrue(check_seconds(good)["passed"])
        for bad in (good.replace("> 0",">= 0"),good.replace("/1000",""),
                    good.replace("last_ms","ttft_ms"),good.replace("elapsed = 0","import os")):
            self.assertFalse(check_seconds(bad)["passed"])

    def test_invoice_source(self):
        from agent15 import prepare
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"quick"
            prepare(root,"invoices",True)
            manifest=json.loads((root/"manifest.json").read_text())
            self.assertEqual([e["path"] for e in manifest],["Lib/csv.py"])
            self.assertIn('KeyError:',(root/"result-0.txt").read_text(encoding="utf-8"))

    def test_invoices(self):
        from import_case import feedback
        request='{"tool":"compare","view":"headers"}'
        self.assertTrue(feedback(0,request)[0]["passed"])
        self.assertIn("manually",feedback(0,"{}")[1])
        for i,fn in [(1,"open"),(2,"gzip.open")]:
            line=f'with {fn}(path, "rt", encoding="utf-8-sig", newline="") as stream:'
            check=feedback(i,line)[0]
            self.assertTrue(check["passed"],check)
            self.assertEqual(len(check["checks"]),6)
            for bad in (line.replace("-sig",""),line.replace('newline=""','newline=None'),
                        line.replace('newline=""','newline="", errors="ignore"'),
                        line.replace('path','get_path()'),line.replace('"rt"','"w"'),
                        line.replace('path','"private.csv"'),line+"\n    call()",
                        line.replace('""','open("other")'),line.replace('"utf-8-sig"','"invalid"')):
                self.assertFalse(feedback(i,bad)[0]["passed"],bad)
        self.assertFalse(feedback(3,"Looks good.")[0]["passed"])

    def test_patch(self):
        expr = "return await asyncio.wait_for(asyncio.shield(shared), timeout)"
        self.assertTrue(recognized_patch(expr))
        self.assertFalse(recognized_patch(expr.replace("asyncio.shield(shared)","shared")))
        self.assertFalse(recognized_patch("print('side effect')\n"+expr))
        self.assertFalse(recognized_patch(expr.replace("timeout)","None)")))


if __name__ == "__main__":
    unittest.main()
