"""Validate the gate replay's list boundaries, orders and rejection of bad samples."""
from collections import Counter
from itertools import permutations
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from linked184 import B, read, summary
from reuse82 import visits


class PanelTest(unittest.TestCase):
    def test_every_expert_length(self):
        for n in range(2049):
            # Build the production list of regular eight-route tiles and the
            # separate one-to-four tail. The quad builder inspects offsets.
            tiles = [j for j in range(0,n,8) if n-j>4]
            quads = [j for j in tiles if j%32==0 and n-j>=29]
            wide = [j for j in quads if j%64==0 and n-j>=61]
            residual = [j for j in quads if j%64==0 and n-j<61]
            pairs,singles,tails,*_ = visits(n)
            self.assertEqual(quads,[x for j in wide for x in (j,j+32)]+residual)
            self.assertEqual(len(wide),(n+3)//64)
            self.assertLessEqual(len(residual),1)
            self.assertEqual(2*len(quads)+pairs%2,pairs)
            self.assertEqual(2*pairs+singles,len(tiles))
            self.assertEqual(tails,int(n>8*len(tiles)))
            self.assertLessEqual(len(wide),32)
            # Unused positions are bounded by three per expert, including
            # counts immediately below 32 and 64.
            padding = 8*len(tiles)+4*tails-n
            self.assertIn(padding,range(4))

    def test_full_and_skewed_windows(self):
        cases = [[64]*256,[2048]*8+[0]*248,[61]*255+[829]]
        for counts in cases:
            self.assertEqual(sum(counts),8*2048)
            quads = [(n+3)//32 for n in counts]
            self.assertLessEqual(sum(quads),536)
            self.assertLessEqual(sum(q//2 for q in quads),268)
            self.assertLessEqual(sum(q%2 for q in quads),256)
            self.assertLessEqual(sum(sorted(quads,reverse=True)[:3]),192)
        self.assertEqual(sum((n+3)//64 for n in cases[-1]),268)

    def test_orders(self):
        rows = read(B/"v184-strip.csv")
        for i in range(0,len(rows),198):
            orders = Counter(tuple(int(r["arm"]) for r in rows[j:j+3]) for j in range(i,i+36,3))
            self.assertEqual(orders,Counter({x:2 for x in permutations(range(3))}))

    def test_invalid_samples(self):
        rows = read(B/"v184-strip.csv")
        for key,value in (("order","2"),("exact","0"),("strip_ms","nan"),("strip_ms","inf"),("arm","7")):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                list(summary([{**rows[0],key:value}]+rows[1:]))
        with self.assertRaises(AssertionError):
            list(summary(rows+rows[:1]))


if __name__=="__main__":
    unittest.main()
