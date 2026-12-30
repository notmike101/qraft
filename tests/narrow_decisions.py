"""Regression checks for the read-distance and causal draft studies."""
from collections import defaultdict
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from reads214 import pairs,family,PASS,SIZE
from yield215 import Evidence,decide


class Narrow(unittest.TestCase):
    def test_consecutive_only(self):
        targets = [{"width":w,"turn":t} for w,t in ((1,0),(2,0),(2,1),(3,1),(1,1),(1,1))]
        self.assertEqual(list(pairs(targets)),[(0,1,2),(4,1,1)])

    def test_distance(self):
        for start in range(40):
            self.assertEqual(sum(SIZE[family((start+d)%40)] for d in range(1,40)),
                             PASS-SIZE[family(start)])

    def test_skip_guards(self):
        self.assertTrue(decide("control",{},1,.74,.51,6)[0])
        for mass,draw in ((.75,.51),(-1,.51),(.74,.5)):
            self.assertEqual(decide("control",{},1,mass,draw,2),(False,None))
        self.assertFalse(decide("draw",{},2,.95,.99,1)[0])
        self.assertFalse(decide("draw",{},1,.95,.75,1)[0])
        self.assertTrue(decide("draw",{},1,.95,.76,1)[0])

    def test_retry(self):
        e = Evidence()
        for _ in range(8):
            self.assertFalse(e.bypass())
            e.observe(1,0)
        self.assertTrue(all(e.bypass() for _ in range(7)))
        self.assertEqual(e.seen,8)
        self.assertFalse(e.bypass())
        e.observe(8,7)
        self.assertFalse(e.bypass())

    def test_partition(self):
        history = defaultdict(Evidence)
        for _ in range(8):
            bypass,e = decide("age",history,2,.1,.1,1)
            self.assertFalse(bypass)
            e.observe(2,0)
        self.assertTrue(decide("age",history,2,.1,.1,1)[0])
        self.assertFalse(decide("age",history,2,.1,.1,3)[0])
        self.assertFalse(decide("age",history,2,.1,.4,1)[0])


class Recurrent(unittest.TestCase):
    def test_state_ownership(self):
        from lane106 import kernels
        for version in (216,217):
            for t,l,arm,i,name,grid in kernels(version):
                if i!=1:
                    continue
                from lane106 import reader_threads
                rows = 2 if "step<2," in name or "delta_eight" not in name else 1
                lanes = 8 if "delta_eight" in name else 16
                threads = reader_threads(version,arm)
                self.assertEqual(threads%32,0)
                self.assertEqual(grid[0]*threads//lanes*rows,4096)
                self.assertEqual(128%(32//lanes*rows),0)

    def test_eight_lane_order(self):
        # Four ordered products per original partial, followed by XOR 16,8,4,2,1.
        for lane in range(8):
            for side in range(2):
                for part in range(2):
                    a = side+2*part
                    for j in range(4):
                        old = 32*j+16*part+8*side+lane
                        packed = old//64*64+old%16*4+(old//16)%4
                        self.assertEqual(old,32*j+8*a+lane)
                        self.assertEqual(packed,(j//2*16+8*side+lane)*4+2*(j%2)+part)
        tree = list(range(32))
        for stride in (16,8,4,2,1):
            tree = [(x,tree[i^stride]) for i,x in enumerate(tree)]
        local = [((i,i+16),(i+8,i+24)) for i in range(8)]
        for stride in (4,2,1):
            local = [(x,local[i^stride]) for i,x in enumerate(local)]
        self.assertEqual(local,tree[:8])


if __name__=="__main__":
    unittest.main()
