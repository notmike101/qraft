"""Keep the portable goal in sync with the last matched launches."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from goal_budget import B, latest_series, milestone, minimum_reply, restart_results


class Restart(unittest.TestCase):
    def test_outdated_checkpoint(self):
        with self.assertRaisesRegex(AssertionError,"restart checkpoint"):
            list(restart_results(latest_series(),"Read the old results."))

    def test_reply_floor(self):
        # Both values round to 300.00 on a two-decimal dashboard.
        self.assertIn("11/12",minimum_reply([299.995494]+[316.0]*11))
        self.assertIn("12/12",minimum_reply([300.0]+[316.0]*11))

    def test_milestone(self):
        def fixture():
            for _ in range(2):
                for agent in (False,True):
                    for on in (False,True):
                        count = 4 if agent else 6
                        intervals = 200 if agent else 320
                        turns = [dict(visible=intervals+1,ttft_ms=10,last_ms=1010,
                                      cached=int(i>0),prefill_ms=155000 if agent else 118000)
                                 for i in range(count)]
                        if on and agent:
                            for r in turns:
                                r["last_ms"] = 1040
                        if on and not agent:
                            turns[0].update(visible=301,last_ms=1010.01)
                        yield "",agent,on,turns
        with patch("request_pairs.starts",return_value=fixture()):
            results = list(milestone(None))
        self.assertEqual([name for name,_,_,_,ok in results if not ok],["slowest","review","follow-ups"])
        self.assertGreater(results[4][2],190)
        self.assertGreater(results[5][2],148)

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
