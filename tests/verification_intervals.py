"""CPU-only regression test for overlapping target kernels in the Nsight Systems export."""
from contextlib import closing
from pathlib import Path
import sqlite3
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from session61 import exclusive_time


class VerificationIntervals(unittest.TestCase):
    def test_overlap_and_gaps(self):
        # A and B overlap, with two simultaneous B launches inside A.
        # The second range has overlapping kernels of the same name.
        # Graphs outside the verification ranges include known tool inputs.
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript("""
                CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT);
                INSERT INTO NVTX_EVENTS VALUES (1,11,'target verify'), (14,24,'target verify');
                CREATE TABLE StringIds (id INTEGER, value TEXT);
                INSERT INTO StringIds VALUES (1,'a'), (2,'b'), (3,'candidates');
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
                    (start INTEGER, end INTEGER, graphId INTEGER, shortName INTEGER);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                    (2,7,1,1), (3,6,1,2), (3,5,1,2), (7,8,1,1), (9,10,1,3),
                    (11,12,1,1), (14,15,2,1), (16,18,2,1), (17,19,2,1), (21,23,2,3),
                    (27,29,3,3), (30,33,4,3), (35,38,5,3), (41,44,6,3);
            """)
            rounds = [dict(width=1, nodes=5, busy_ns=7), dict(width=2, nodes=4, busy_ns=6)]
            rows = exclusive_time(db, rounds)
            got = {(r["width"], r["kernel"]): r["exclusive_ns"] for r in rows}
            self.assertEqual(got, {
                (1,"a"): 3, (1,"b"): 0, (1,"candidates"): 1, (1,"overlap"): 3,
                (2,"a"): 3, (2,"overlap"): 1, (2,"candidates"): 2,
            })
            self.assertEqual(sum(r["calls"] for r in rows), 9)
            self.assertEqual(sum(r["kernel_ns"] for r in rows), 19)
            self.assertEqual(sum(got.values()), 13)
            rounds[1]["busy_ns"] = 5
            with self.assertRaises(AssertionError):
                exclusive_time(db, rounds)


if __name__ == "__main__":
    unittest.main()
