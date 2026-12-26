"""Exercise expert replacement across known inputs and generated replies."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from reuse42 import replay


class Reuse(unittest.TestCase):
    def setUp(self):
        self.prior = np.full((40, 256), 1/256)
        self.cap = np.full(40, 160)

    def group(self, *ids):
        assert len(ids) % 8 == 0
        counts = np.bincount(ids, minlength=256).astype(np.uint8)
        return np.tile(counts, (1, 40, 1))

    def probe(self, parts, weight, credit):
        return replay(parts, self.cap, self.prior, True, weight, .9, credit)

    def test_all_active_experts_and_permanent_slots(self):
        # A new block needs all 64 replaceable slots at once, even without
        # credit for the known input. Retain all 96 protected ranks.
        wide = self.group(*range(192, 256))
        parts = [wide, wide, self.group(*range(64)), self.group(*range(64, 96))]
        np.testing.assert_array_equal(self.probe(parts, 8, 0), np.tile([[64], [0], [0], [0]], (1, 40)))

    def test_known_input_credit(self):
        # A tie would evict 96. A known input hit breaks it in favor of 96.
        parts = [self.group(*range(7), 96), self.group(*range(7), 160), self.group(*range(7), 96)]
        self.assertTrue((self.probe(parts, 0, 0)[2] == 1).all())
        self.assertTrue((self.probe(parts, 0, 1)[2] == 0).all())

    def test_recent_hit_can_outweigh_prior(self):
        # Rank 159 has low initial frequency, but appears just before the
        # miss. Its extra short-term credit changes which expert survives.
        self.prior[:, :159] = 1.6/256
        self.prior[:, 159] = .1/256
        self.prior[:, 160:] = 1.5/(96*256)
        parts = [self.group(*range(7), 159), self.group(*range(7), 160), self.group(*range(7), 159)]
        self.assertTrue((self.probe(parts, 0, 1)[2] == 1).all())
        self.assertTrue((self.probe(parts, 2, 1)[2] == 0).all())

    def test_insufficient_capacity(self):
        self.cap[0] = 159
        with self.assertRaises(AssertionError):
            self.probe([], 2, 1)


if __name__ == "__main__":
    unittest.main()
