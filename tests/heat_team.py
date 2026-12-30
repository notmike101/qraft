"""Validate sweep boundaries, idle accounting, and four-warp tile coverage."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from heat210 import elapsed,window,ENDS
from team211 import prices
from budget213 import layouts,price
from cooling210 import WAITS
from opening58 import read,B


class Heat(unittest.TestCase):
    def test_sampling(self):
        def point(t):
            return {"requested_s":90,"elapsed_s":t,"memory.free":23500,"power.limit":350,"utilization.gpu":0}
        rows = [point(i*5+0.1) for i in range(19)]
        self.assertEqual(elapsed(rows,90),90.1)
        self.assertEqual(elapsed([dict(point(0.1),requested_s=0)],0),0.1)
        self.assertEqual(WAITS,(90,0,0,90))
        for bad in (rows[:-1],rows[1:],rows[:5]+rows[6:],
                    [dict(rows[0],**{"utilization.gpu":25}),*rows[1:]]):
            with self.assertRaises(AssertionError):
                elapsed(bad,90)

    def test_clock_interval(self):
        samples = [dict(seconds=t/2,phase="prefill",sm_mhz=1500-t,watts=300,core_c=77,gpu_pct=99,
                        idle=0,sw_thermal_us=t*100,power_us=0,brake_us=0,hw_thermal_us=0)
                   for t in range(30)]
        stats = window(samples,2,12)
        self.assertEqual((stats["samples"],stats["span_s"],stats["sm_mhz"],stats["sw_thermal_us"]),
                         (21,10,1486,2000))
        samples[7]["sw_thermal_us"]=0
        with self.assertRaises(AssertionError):
            window(samples,2,12)


class Team(unittest.TestCase):
    def test_tiles(self):
        for n,m in ((2048,12288),(2048,8192),(4096,2048)):
            rows = [4*(16*z+x)+r for z in range(m//64) for x in range(16) for r in range(4)]
            self.assertEqual(rows,list(range(m)))
            tokens = [16*(4*y+w)+t for y in range(4) for w in range(4) for t in range(16)]
            self.assertEqual(tokens,list(range(256)))
            # Every consumer sees the same K order as the original projection.
            for lane in range(32):
                seq = [128*(base+u)+32*f+lane for base in range(0,n//128,4)
                       for u in range(4) for f in range(4)]
                self.assertEqual(seq,list(range(lane,n,32)))

    def test_locality_tiles(self):
        for m in (12288,8192,2048):
            for warps in (6,12):
                stripes = 24//warps
                rows = [((z*stripes+x)*warps+w)*4 for z in range((m+95)//96)
                        for x in range(stripes) for w in range(warps)]
                self.assertEqual([r for r in rows if r<m],list(range(0,m,4)))
                self.assertLess(len(rows)*4-m,96)
                self.assertEqual((12//warps)*warps,12)

    def test_two_dimensions(self):
        for registers in (167,168):
            self.assertEqual(list(layouts(registers)),[(4,3),(6,2)])
        self.assertEqual(list(layouts(171)),[])
        for n,m in ((2048,12288),(2048,8192),(4096,2048)):
            for consumers,groups,coverage,scratch in ((4,3,15/16,33792),(6,2,m//24*24/m,50688)):
                one = price(n,m,consumers,groups,1)
                two = price(n,m,consumers,groups,2)
                self.assertEqual((one[0],two[0]),(coverage,coverage))
                self.assertEqual((one[2],two[2]),(scratch,2*scratch))
                self.assertAlmostEqual(two[1]-one[1],n//512)

    def test_model(self):
        rows = list(prices())
        self.assertEqual(len(rows),27)
        for shape in ("gdn","qsa","out"):
            sums = [sum(s for key,arm,s in rows if key==shape and arm==a) for a in (1,2,3)]
            self.assertTrue(0<sums[0]<sums[1]<sums[2])
        spans = read(B/"v209-sweeps.csv")
        self.assertEqual(tuple(int(r["start_token"])+int(r["chunks"])*256 for r in spans),ENDS)


if __name__=="__main__":
    unittest.main()
