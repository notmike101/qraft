"""Verify Q6_K plane arithmetic and routed timing controls independently."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from six207 import B,LAYERS,SEEDS,read,summary,price


class SixPair(unittest.TestCase):
    def test_packed_offsets(self):
        # Enumerate every combination inside a 6,720-byte weight tile.
        # Reference block indexing follows grouped.cuh. The candidate
        # computes a warp base once and advances each plane separately.
        for warp in range(4):
            for row in range(4):
                for lane in range(32):
                    for k in range(2):
                        b = 2*row+k
                        block = (4*warp+row)*2+k
                        ref = (4*(32*block+lane),4096+2*(32*block+lane),
                               6144+8*(2*block+lane//16),6656+2*block)
                        alt = (4*(256*warp+lane+32*b),4096+2*(256*warp+lane+32*b),
                               6144+8*(warp*16+lane//16+2*b),6656+4*(4*warp+row)+2*k)
                        self.assertEqual(ref,alt)
                        self.assertEqual(alt[2]%8,0)
                        self.assertLess(alt[-1],6720)
        self.assertLess(255*128*6720+127*6720+6719,2**31)

    def test_activation_order(self):
        for tile in (0,1,97,2142):
            for lane in range(32):
                for group in range(4):
                    ref = [(2*tile+group)*512+k+j*32+lane for k in (0,256) for j in range(8)]
                    alt = [1024*tile+lane+512*group+256*k+32*j for k in range(2) for j in range(8)]
                    self.assertEqual(ref,alt)

    def test_no_missing_rank_or_reordered_launch(self):
        events = read(B/"v207-strip.csv")
        for field in ("order","arm","exact","layer","start","seed"):
            with self.subTest(field=field), self.assertRaises(AssertionError):
                list(summary([dict(events[0],**{field:"-2"}),*events[1:]],SEEDS,LAYERS))

    def test_full_strip_weighting(self):
        events = read(B/"v207-strip.csv")
        for r in events:
            if int(r["pass"])>=0:
                r["strip_ms"] = str(100-int(r["arm"]))
        rows = list(price(list(summary(events,SEEDS,LAYERS))))
        self.assertEqual(len(rows),24)
        for r in rows:
            self.assertAlmostEqual(r["estimated_delta_s"],-r["arm"]*r["interval_s"]/100,places=6)


if __name__=="__main__":
    unittest.main()
