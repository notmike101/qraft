"""CPU-only regression tests for expert retention. Run with python tests/aging34.py."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from age34 import replay


class Retention(unittest.TestCase):
    def setUp(self):
        self.cap = np.full(40, 160)
        # A deterministic tie among the 256 scores. Slots 0..159 are resident.
        self.prior = np.full((40, 256), 1.0 / 256)

    @staticmethod
    def group(*ids):
        assert len(ids) % 8 == 0
        counts = np.bincount(ids, minlength=256).astype(np.uint8)
        return np.tile(counts, (1, 40, 1))

    def run_policy(self, parts, keep=96):
        return replay(parts, self.cap, self.prior, keep, .999, "row", "once")

    def test_full_batch_protected_and_reusable(self):
        # Fill every replaceable slot at once. Reusing all 64 routes should
        # cost zero, and the first protected experts must still be resident.
        full = self.group(*range(192, 256))
        counts = self.run_policy([full, full, self.group(*range(8)), self.group(*range(96, 104))])
        np.testing.assert_array_equal(counts, np.tile([[64], [0], [0], [8]], (1, 40)))

    def test_count_unique_fills(self):
        # Repeated routes need just one fill each. Active older experts
        # must stay resident even when all their initial scores are tied.
        ids = [96, 97, 98, 99, 160, 161, 162, 163]
        batch = self.group(*(ids * 8))
        counts = self.run_policy([batch, self.group(*ids)])
        np.testing.assert_array_equal(counts, np.tile([[4], [0]], (1, 40)))

    def compare_victims(self, score97, first, clock, credit):
        # Experts 96 and 97 start in the last two resident slots. A new
        # request must evict exactly one of them. Probe 96 to see which.
        scores = np.zeros((40, 256))
        scores[:, :96] = 1.6
        scores[:, 96:98] = (.1, score97)
        scores[:, 98:160] = 1.5
        scores[:, 160:] = (256. - scores[0].sum()) / 96
        probe = [first, self.group(*range(7), 160), self.group(*range(7), 96)]
        return replay(probe, self.cap, scores / 256., 96, .999, clock, credit)[-1]

    def test_repeat_credit_changes_victim(self):
        first = self.group(*range(6), 96, 97, *range(7), 96)
        self.assertTrue((self.compare_victims(.3, first, "row", "count") == 0).all())
        self.assertTrue((self.compare_victims(.3, first, "row", "once") == 1).all())

    def test_row_clock_changes_victim(self):
        first = self.group(*range(7), 96, *(list(range(8)) * 7))
        self.assertTrue((self.compare_victims(1.105, first, "round", "once") == 1).all())
        self.assertTrue((self.compare_victims(1.105, first, "row", "once") == 0).all())

    def test_bad_capacity(self):
        with self.assertRaises(AssertionError):
            self.run_policy([self.group(*range(8))], 97)


if __name__ == "__main__":
    unittest.main()
