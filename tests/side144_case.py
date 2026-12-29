"""Check causal sibling decisions and accounting without any model files."""
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from side144 import POLICIES, WIDTHS, choose, score


class Siblings(unittest.TestCase):
    def test_no_room(self):
        for policy in POLICIES:
            for width in (1,2):
                self.assertEqual(choose(policy,width,[],[],.5),-1)

    def test_depth(self):
        ranks = [(1,.98,2,.01),(1,.51,2,.49),(1,.4,2,.3)]
        self.assertEqual(choose("probability",4,ranks,[.1,.2,.3],0),1)
        self.assertEqual(choose("first_only",4,ranks,[.1,.2,.3],0),-1)
        self.assertEqual(choose("preview",4,ranks,[.1,.8,.9],.5),1)
        self.assertEqual(choose("control",4,ranks,[.1,.8,.9],.5),-1)
        self.assertEqual(choose("probability",4,[(1,.9,2,.1)]*3,[.1]*3,0),-1)

    def test_leaf_cannot_continue(self):
        ranks = np.array([[1,.6,2,.4]]*7)
        for width in WIDTHS:
            for tokens in product((1,2,3),repeat=width-1):
                linear = next((i for i,x in enumerate(tokens) if x!=1),width-1)
                for d in range(-1,width-2):
                    # Count agreement by explicitly constructing the available
                    # paths. A leaf never gets the remaining leader suffix.
                    paths = [(1,)*(width-1)] if d<0 else [(1,)*(width-2),(1,)*d+(2,)]
                    best = max(next((i for i,x in enumerate(path) if tokens[i]!=x),len(path))
                               for path in paths)
                    self.assertEqual(score(width,d,linear,ranks,tokens),(best+1,best>linear,best<linear))
        self.assertEqual(score(1,-1,0,ranks,[]),(1,False,False))


if __name__=="__main__":
    unittest.main()
