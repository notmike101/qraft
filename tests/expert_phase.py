"""Small synthetic expert streams, independent of the frozen review."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from phase198 import POLICIES, replay


def batch(*rows):
    demand = np.zeros((1,256),np.uint8)
    for row in rows:
        assert len(set(row))==len(row)==8
        demand[0,list(row)] += 1
    return demand


def misses(seq,policy,slots=16):
    return [int(n[0]) for _,_,_,n in replay(seq,np.array([slots]),np.ones((1,256))/256,policy)]


class PhaseTest(unittest.TestCase):
    def test_active_protection(self):
        first = batch(range(8))
        new = batch(range(8),range(16,24))
        # The eight active residents cannot be evicted by the simultaneous misses.
        for policy in POLICIES:
            self.assertEqual(misses([[first,new,new,first]],policy),[0,8,0,0])

    def test_width_and_overlap(self):
        wide = batch(*(range(i*8,i*8+8) for i in range(8)))
        repeated = batch(*(range(80,88) for _ in range(8)))
        for policy in POLICIES:
            self.assertEqual(misses([[],[wide],[repeated,repeated],[wide]],policy,64),[0,8,0,8])

    def test_future_independence(self):
        seq = [[],[batch(range(8))],[batch(range(16,24))],[batch(range(8,16))]]
        for policy in POLICIES:
            past = misses(seq,policy)
            for start in (0,64,248):
                self.assertEqual(misses(seq+[[batch(range(start,start+8))]],policy)[:-1],past)

    def test_shared_residency_across_phases(self):
        new = batch(range(16,24))
        for policy in POLICIES:
            self.assertEqual(misses([[],[new],[new],[new]],policy),[8,0,0])


if __name__=="__main__":
    unittest.main()
