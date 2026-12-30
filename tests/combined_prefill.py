"""Protect mixed boolean/value flags and the recurrent launch classification."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import session218
import trials108
import trials209
import trials218
import trials219
import session219
import session220
import trials220


class Combined(unittest.TestCase):
    def test_settings(self):
        self.assertEqual(trials108.PAIRS.arguments,("--lane-delta",))
        self.assertEqual(trials209.PAIRS.arguments,("--paired-experts","both"))
        series = trials218.PAIRS
        self.assertEqual(series.arguments,("--lane-delta","--lane-delta-64","--paired-experts","both"))
        self.assertEqual(series.inherited,trials209.PAIRS.inherited)
        self.assertEqual(series.inherited[-1],"--eight-chunks")
        self.assertFalse(set(series.inherited).intersection(series.arguments))

    def test_mix(self):
        series = trials219.PAIRS
        self.assertEqual(series.binary,trials218.PAIRS.binary)
        self.assertEqual(series.arguments,("--lane-delta","--lane-delta-64","--stream-narrow",
                                           "--reuse-prefill","--bounded-values","--prompt-filter"))
        self.assertEqual(series.inherited,trials218.PAIRS.inherited)
        self.assertEqual([(agent,on) for _,agent,on in series.runs],
                         [(agent,on) for _,agent,on in trials218.PAIRS.runs])
        self.assertFalse(set(series.arguments).intersection(series.inherited))
        self.assertIn(("boundedValues",9,4,256),session219.SHAPES)
        self.assertIn(("reader",512,1,1),session219.SHAPES)
        self.assertIn(("parityDown",1,32,17),session219.SHAPES)

    def test_stage(self):
        series = trials220.PAIRS
        self.assertNotEqual(series.binary,trials219.PAIRS.binary)
        self.assertEqual(series.arguments,(*trials219.PAIRS.arguments,"--stage-draft"))
        self.assertEqual(series.inherited,trials219.PAIRS.inherited)
        self.assertEqual(session220.SHAPES,session219.SHAPES)
        self.assertEqual([(agent,on) for _,agent,on in series.runs],
                         [(agent,on) for _,agent,on in trials219.PAIRS.runs])

    def test_order(self):
        runs = trials218.PAIRS.runs
        self.assertEqual(len(set(label for label,_,_ in runs)),8)
        for agent in (False,True):
            self.assertEqual([on for _,a,on in runs if a==agent],[agent,not agent,not agent,agent])
        self.assertEqual([a for _,a,_ in runs],[True,True,False,False,False,False,True,True])

    def test_grids(self):
        reader = "void lane_delta::reader<(int)4, (bool)0, (int)8>("
        producer = "void lane_delta::producer<(int)4, (bool)0, (bool)0>("
        self.assertEqual(session218.classify(reader,512,1,1),"recurrence")
        self.assertEqual(session218.classify(producer,64,256,1),"prompt_taps")
        with self.assertRaises(AssertionError):
            session218.classify(reader,256,1,1)
        with self.assertRaises(AssertionError):
            session218.classify(reader.replace("(int)8","(int)4"),512,1,1)
        self.assertIn(("reader",512,1,1),session218.SHAPES)


if __name__=="__main__":
    unittest.main()
