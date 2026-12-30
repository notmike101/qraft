"""Guard the Q8 replay against mismatched shapes, orders and counts."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from opening58 import B, read
import carry203
import pair205


class Loop(unittest.TestCase):
    def test_controls(self):
        for v in (203,204):
            rows = read(B/f"v{v}-events.csv")
            stats = list(carry203.summarize(rows))
            self.assertEqual(len(stats),162)
            self.assertEqual(len(list(carry203.weighted(stats))),36)
            rows[0]["arm"] = "3"
            with self.assertRaises(AssertionError):
                list(carry203.summarize(rows))

    def test_pair(self):
        rows = read(B/"v205-events.csv")
        stats = list(pair205.summarize(rows))
        self.assertEqual(len(stats),108)
        self.assertEqual(len(list(pair205.estimate(stats))),24)
        for k in ("inputs","outputs","exact","arm","before_mhz"):
            with self.subTest(field=k),self.assertRaises(AssertionError):
                list(pair205.summarize([dict(rows[0],**{k:"-1"}),*rows[1:]]))

    def test_symmetric_drift(self):
        rows = read(B/"v205-events.csv")
        for r in rows:
            r["us"] = str((100+int(r["slot"])*4)*(0.98 if int(r["arm"])%2 else 1))
        for r in pair205.summarize(rows):
            self.assertEqual(r["change_pct"],-2)


if __name__=="__main__":
    unittest.main()
