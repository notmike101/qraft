"""Compare suffix pricing with exhaustive enumeration on short fabricated turns."""
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from frontier150 import control, minimum


def enumerate_paths(matches, cap, prices, pos=0):
    if pos>=len(matches):
        yield 0,0
        return
    for width,price in prices.items():
        if width!=1 and cap-pos<8:
            continue
        step = min(1+matches[pos],width)
        for cost,rounds in enumerate_paths(matches,cap,prices,pos+step):
            yield price+cost,rounds+1


class Pricing(unittest.TestCase):
    def test_optimality(self):
        for cap in (5,8,9,16):
            for matches in product((0,1,3),repeat=5):
                prices = {1:6,2:9,3:10,4:13,6:17,8:19}
                self.assertEqual(minimum(matches,cap,prices),min(enumerate_paths(matches,cap,prices)))

    def test_non_greedy(self):
        # Taking two here forfeits the next, cheaper four-position block.
        self.assertEqual(minimum([1,3,0,0,0],16,{1:6,2:9,4:12}),(18,2))

    def test_cap_and_eos(self):
        self.assertEqual(minimum([7]*7,8,{1:6,8:12}),(12,1))
        self.assertEqual(minimum([6]*6,7,{1:6,8:12}),(36,6))
        self.assertEqual(minimum([2,1,0],12,{1:6,4:12}),(12,1))

    def test_bad_inputs(self):
        for prices in ({2:7},{1:float("nan")},{1:3,5:1},{1:0}):
            with self.assertRaises(AssertionError):
                minimum([1],10,prices)

    def test_replay(self):
        frames = [(1,2,2),(0,0,0),(2,-2,1),(0,1,1)]
        visits,accepted,skips = control(frames,12,4)
        self.assertEqual((visits,accepted,skips),({2:1,1:2},{2:1,1:0},1))
        with self.assertRaises(AssertionError):
            control([(1,2,2),(0,1,1)],12,2)
        with self.assertRaises(AssertionError):
            control([(0,2,2),(0,0,0)],12,2)


if __name__=="__main__":
    unittest.main()
