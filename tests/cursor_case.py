"""End-to-end checks for the six-turn local tool protocol."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from cursor_case import feedback, run, ORIGINAL, validated

GOOD="tenant=:tenant AND (stamp,id)<(:stamp,:id)"
ALT="tenant = :tenant AND (stamp < :stamp OR (stamp = :stamp AND id < :id))"


class Cursor(unittest.TestCase):
    def test_boundary(self):
        for where in (GOOD,ALT):
            for case in ("simple","burst","mixed"):
                self.assertTrue(run(where,case)["passed"])
        self.assertTrue(run(ORIGINAL,"simple")["passed"])
        self.assertFalse(run(ORIGINAL,"burst")["passed"])
        for bad in (GOOD.replace("<","<="), GOOD.split(" AND ")[1],
                    "tenant=:tenant AND stamp<:stamp OR (stamp=:stamp AND id<:id)"):
            self.assertFalse(run(bad,"mixed")["passed"])

    def test_grammar(self):
        for expr in (" ","load_extension(id)","tenant;","--id","stamp OR 1","select id",None,["id"]):
            with self.assertRaises(ValueError):
                validated(expr)

    def test_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for i,call in enumerate([{"read":"../repo.py"},{"test":"burst"},{"where":GOOD},
                                     {"read":"repo.py"},{"test":"mixed"}]):
                verdict,msg=feedback(i,json.dumps(call),root)
                self.assertEqual(verdict["passed"],i>=2)
                if i==3:
                    self.assertIn(validated(GOOD),msg)
            v,_=feedback(5,"Tenant stamp and id. Mixed and burst.",root)
            self.assertTrue(v["passed"] and v["reproduced"])
            feedback(0,json.dumps({"where":ORIGINAL}),root)
            v,_=feedback(5,"Tenant stamp and id. Mixed and burst.",root)
            self.assertFalse(v["passed"])


if __name__=="__main__":
    unittest.main()
