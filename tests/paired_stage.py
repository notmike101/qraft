"""Check paired strip comparisons, clock splits and duration pricing."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from paired208 import B,clocks,compare,read,weighted


class PairedStage(unittest.TestCase):
    def setUp(self):
        self.rows = read(B/"v208-strip.csv")

    def test_reject_damaged_trials(self):
        for field in ("arm","layer","seed","order","exact","start","pass","before_mhz","after_mhz"):
            with self.subTest(field=field),self.assertRaises(AssertionError):
                list(compare([dict(self.rows[0],**{field:"-1"}),*self.rows[1:]]))

    def test_all_pairs(self):
        for row in self.rows:
            if int(row["pass"])>=0:
                row["strip_ms"]=str((100,90,81)[int(row["arm"])])
                row["before_mhz"]=row["after_mhz"]="1305"
        stats = list(compare(self.rows))
        self.assertEqual(len(stats),720)
        for r in stats:
            self.assertEqual(r["change_pct"],-19 if r["arm"]-r["base"]==2 else -10)
        for r in clocks(self.rows):
            self.assertEqual(r["pairs"],r["same_pairs"])
            self.assertEqual(r["median_pct"],r["same_pct"])
        self.rows[0]["after_mhz"]="1290"
        self.assertEqual(sum(r["pairs"]-r["same_pairs"] for r in clocks(self.rows)),2)

    def test_no_credit_for_unchanged_q5(self):
        for row in self.rows:
            if int(row["pass"])>=0:
                row["strip_ms"]="99" if row["down"]=="5" and row["arm"]=="1" else "100"
        totals = list(weighted(list(compare(self.rows))))
        self.assertEqual(len(totals),36)
        for r in totals:
            if r["arm"]==1:
                self.assertEqual(r["q4q5_pct"],-1)
                self.assertEqual(r["estimated_delta_s"],0)


if __name__=="__main__":
    unittest.main()
