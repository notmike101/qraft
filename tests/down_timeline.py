"""Exercise overlap accounting and schedule metadata without CUDA or private files."""
from pathlib import Path
import sqlite3
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from exposure194 import exposure, layout
import joins196


class Timeline(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE StringIds(id,value);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,shortName,gridX,gridY,gridZ);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET(start,end);
            INSERT INTO StringIds VALUES(0,'project');
        """)

    def test_clipped_and_simultaneous(self):
        self.db.executescript("""
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (10,40,0,128,1072,1),(20,25,0,128,256,1),(40,60,0,128,816,1);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES(5,15),(18,24),(55,70);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES(22,28);
        """)
        self.assertEqual(list(exposure(self.db,10,60)),[(1072,30,15,10,5),(816,20,15,5,0)])

    def test_six_chunk_remainder(self):
        for v in (147,192):
            rows = list(layout(v))
            self.assertEqual(len(rows),3572)
            self.assertEqual([r["layer"] for r in rows if r["chunks"]==6],list(range(2,40)))
            self.assertEqual({r["position"] for r in rows if r["chunks"]==6},{151552})
            self.assertEqual(sum(r["pairs"] for r in rows if r["chunks"]==8 and r["down"]==6),2137465)

    def test_pair_limits(self):
        for expert in (0,255):
            for tile in (0,2142):
                for offset in range(0,2048,16):
                    for n in range(13,17):
                        word = tile | (expert<<12) | ((offset//16)<<20) | (n<<27)
                        self.assertLess(word,1<<32)
                        self.assertEqual((word&4095,(word>>12)&255,16*((word>>20)&127),word>>27),
                                         (tile,expert,offset,n))

    def test_join_lag_and_missing_branch(self):
        self.db.executemany("INSERT INTO StringIds VALUES(?,?)",enumerate(joins196.NAMES,1))
        for layer in range(40):
            # Even layers end on the resident branch, odd layers on the cold branch.
            t = 100*layer
            intervals = [(1,3),(4,12),(13,30),(5,24 if layer%2 else 35),(36,46)]
            for k,(a,b) in enumerate(intervals,1):
                self.db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,?,?,?,?)",
                                (t+a,t+b,k,8,1,2))
        with patch.object(joins196,"intervals",return_value=[(0,4000,"known",1,8,1)]):
            rows = list(joins196.capture(self.db,192))
            self.assertEqual(len(rows),40)
            self.assertEqual(sum(r["cold_tail_ns"] for r in rows),120)
            self.assertEqual(sum(r["hot_tail_ns"] for r in rows),100)
            self.assertEqual(sum(r["copy_overlap_ns"] for r in rows),280)
            self.db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start=13")
            with self.assertRaises(AssertionError):
                list(joins196.capture(self.db,192))


if __name__=="__main__":
    unittest.main()
