"""Exercise live phase option errors without starting the model or loading private sessions."""
import io
from contextlib import redirect_stderr
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import agent15
from live201 import B, metrics, read


class LivePhase(unittest.TestCase):
    def test_requires_all_dependencies(self):
        guards = [["--known-input"],["--cold-separate"],["--row-aging"],["--protected-experts","0"]]
        for missing in guards:
            options = [s for args in guards if args!=missing for s in args]
            message = io.StringIO()
            with self.subTest(missing=missing), patch.object(sys,"argv",
                    ["agent15","cache","phase-test","--phase-aging",*options]), redirect_stderr(message), \
                    patch.object(agent15,"prepare",side_effect=AssertionError("started session")):
                with self.assertRaises(SystemExit) as error:
                    agent15.main()
                self.assertEqual(error.exception.code,2)
                self.assertIn("--phase-aging needs",message.getvalue())

    def test_public_flags(self):
        flags = (B/"v201-agent.args").read_text().splitlines()
        with patch.object(sys,"argv",["agent15","cache","phase-test","--count",*flags]), \
                patch.object(agent15,"prepare"), patch.object(agent15.subprocess,"run") as launch:
            agent15.main()
        cmd = launch.call_args.args[0]
        for flag in ("--phase-aging","--row-aging","--known-input","--cold-separate","--eight-chunks"):
            self.assertEqual(cmd.count(flag),1)
        self.assertEqual(cmd[cmd.index("--expert-keep")+1],"0")
        self.assertNotIn("--audit-experts",cmd)
        self.assertNotIn("--audit-draws",cmd)

    def trial(self):
        return read(B/"v201-trials.csv")[:4]

    def test_pooled_intervals(self):
        rows = self.trial()
        result = metrics(rows)
        self.assertAlmostEqual(result["rate"]*result["stream"],4511)
        self.assertAlmostEqual(result["follow_rate"]*result["follow"],2979)
        self.assertAlmostEqual(result["follow"],sum(float(r["last_ms"])/1000 for r in rows[1:]))

    def test_guard_and_integrity(self):
        for i,key,value in ((0,"cached","1"),(0,"evaluated","192573"),(1,"free",str(640*2**20-1)),
                            (2,"known_ms","0"),(3,"rollbacks","0"),(2,"passed","False")):
            with self.subTest(key=key):
                rows = self.trial()
                rows[i][key] = value
                with self.assertRaises(AssertionError):
                    metrics(rows)


if __name__=="__main__":
    unittest.main()
