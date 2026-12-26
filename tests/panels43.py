"""CPU checks for the v43 profiler intervals and expert eviction replay."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from panel_trace import active
from recent43 import replay


class Overlap(unittest.TestCase):
    def test_concurrent(self):
        self.assertEqual(active([]), 0)
        self.assertEqual(active([(7, 12), (3, 8), (4, 5), (12, 14), (17, 19)]), 13)
        transfer = [(1, 9), (5, 8), (12, 14)]
        work = [(4, 11), (13, 14)]
        self.assertEqual(active(transfer + work) - active(work), 4)


class Eviction(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.prior = np.zeros((1, 256))
        self.prior[0, :159] = .9999 / 159
        self.prior[0, 159] = .0001
        self.cap = np.asarray([160])
        self.sizes = np.asarray([200])

    def part(self, *ids):
        import numpy as np
        x = np.zeros((len(ids), 1, 256), dtype=np.uint8)
        x[:, 0, :7] = 1
        for i, index in enumerate(ids):
            x[i, 0, index] = 1
        return x

    def test_recent_protection_across_phases(self):
        parts = [self.part(), self.part(159), self.part(160, 159)]
        control, recent = [list(replay(parts, self.sizes, self.cap, self.prior, w)) for w in (0, 1)]
        self.assertEqual(control[:2], [(0, 0, 0, 0, 0), (1, 0, 0, 0, 0)])
        self.assertEqual(control[-1], (2, 2, 2, 200, 400))
        self.assertEqual(recent[-1], (2, 1, 1, 200, 200))

    def test_current_routes_have_priority(self):
        import numpy as np
        block = np.zeros((1, 1, 256), dtype=np.uint8)
        block[0, 0, 96:159] = 1
        block[0, 0, 160] = 1
        parts = [self.part(159), block, self.part(159)]
        result = list(replay(parts, self.sizes, self.cap, self.prior, 128))
        self.assertEqual(result[1], (1, 1, 1, 200, 200))
        self.assertEqual(result[2], (1, 1, 1, 0, 200))


if __name__ == "__main__":
    unittest.main()
