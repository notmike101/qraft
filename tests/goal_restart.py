"""Keep the portable goal in sync with the last matched launches."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from goal_budget import B, latest_series, minimum_reply, restart_results


class Restart(unittest.TestCase):
    def test_outdated_checkpoint(self):
        with self.assertRaisesRegex(AssertionError,"restart checkpoint"):
            list(restart_results(latest_series(),"Read the old results."))

    def test_reply_floor(self):
        # Both values round to 300.00 on a two-decimal dashboard.
        self.assertIn("11/12",minimum_reply([299.995494]+[316.0]*11))
        self.assertIn("12/12",minimum_reply([300.0]+[316.0]*11))

    def test_paired_report(self):
        checkpoint = (B.parent/"docs/PERFORMANCE_GOAL.md").read_text(encoding="utf-8").split(
            "## Resume here\n",1)[1].split("Print the reusable objective",1)[0]
        lines = list(restart_results(latest_series(),checkpoint))
        self.assertEqual(len(lines),9)
        for case in ("Fixed","Review"):
            for arm in ("control","candidate"):
                self.assertEqual(sum(s.startswith(f"{case}, {arm} first,") for s in lines),1)
                self.assertEqual(sum(s.startswith(f"{case} {arm} averaged") for s in lines),1)


if __name__=="__main__":
    unittest.main()
