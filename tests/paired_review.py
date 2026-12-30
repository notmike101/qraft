"""Guard the argument and trace accounting used for v209."""
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import session209
import trials147
from trials209 import PAIRS
from opening58 import read
from clock209 import errors


class Review(unittest.TestCase):
    def test_only_one_option_takes_a_value(self):
        self.assertEqual(PAIRS.arguments,("--paired-experts","both"))
        self.assertEqual(trials147.PAIRS.arguments,("--eight-chunks",))
        for bad in [replace(PAIRS,flags=("--a","--b")),replace(PAIRS,flag_value="--b")]:
            with self.assertRaises(AssertionError):
                _ = bad.arguments

    def test_damaged_capture(self):
        for name,field in [("profile-turns","free"),("audit","match"),("targets","nodes"),
                           ("stages","down16_ns"),("stages","chunks"),("verification","exclusive_ns"),
                           ("timeline","summed_ns"),("sweeps","h2d_bytes"),("checks","sha256")]:
            def altered(path):
                rows = read(path)
                if path.name==f"v209-{name}.csv":
                    rows[0][field]="-1"
                return rows
            with self.subTest(table=name,field=field),patch.object(session209,"read",altered):
                with self.assertRaises(AssertionError),redirect_stdout(StringIO()):
                    session209.check()

    def test_classification(self):
        for kernel,grid,family in (("folded_gate::project",(64,536,1),"gate_panel"),
                                   ("six_pair::product",(128,1072,1),"down")):
            self.assertEqual(session209.classify(kernel+"<",*grid),family)
            with self.assertRaises(AssertionError):
                session209.classify(kernel+"<",1,1,1)

    def test_clock_sensitivity(self):
        self.assertEqual(errors(((10,1200),(8,1500))),(2,0))
        self.assertEqual(errors(((10,1200),(10,1500))),(0,2))


if __name__=="__main__":
    unittest.main()
