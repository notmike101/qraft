"""Protect equal-token comparisons when two builds move the sweep boundary."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from sweep108 import equal_work
import sweep76
import sweep147


class IntervalTest(unittest.TestCase):
    def test_common_endpoints(self):
        for agent in (False,True):
            old = sweep76.plan(agent).ends
            new = sweep147.plan(agent).ends
            self.assertEqual(old[1]-new[1],512)
            for arm in (old,new):
                self.assertEqual(arm[0],79872)
                self.assertEqual(arm[2],192256 if agent else 149760)
            for mid in (75,110):
                control = dict(zip([0,*old[:3],old[-1]],[0,60,105,120,122],strict=True))
                candidate = dict(zip([0,*new[:3],new[-1]],[0,59,mid,116,119],strict=True))
                self.assertEqual(equal_work(control,candidate),{old[0]:1,old[2]:3,old[-1]:-1})

    def test_same_plan(self):
        self.assertEqual(equal_work({0:0,1:3,2:5},{0:0,1:2,2:7}),{1:1,2:-3})

    def test_invalid(self):
        for clock in ({0:0,1:1},{0:0,1:3,2:2},{0:1,2:4},{0:0,2:4,1:5}):
            with self.assertRaises(AssertionError):
                equal_work({0:0,1:1,2:2},clock)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    unittest.main()
