"""Measure the interaction between v154 prefill and v161 narrow verification."""
import sys

from session162 import BINARY, SHAPES, save
from sweep147 import plan as control
from sweep154 import plan
from trials62 import Series
import trials85
import trials154
import trials161

RUNS = [
    ("agent162-cache-ten162", True, True),
    ("agent161-cache-keep162", True, False),
    ("v161-keep162", False, False),
    ("v162-ten162", False, True),
    ("v162-ten162b", False, True),
    ("v161-keep162b", False, False),
    ("agent161-cache-keep162b", True, False),
    ("agent162-cache-ten162b", True, True),
]


def reference(agent):
    return "agent161-cache-stream161" if agent else "v161-stream161"


previous = trials161.PAIRS
PAIRS = Series(162,RUNS,BINARY,previous.binary,reference,("--ten-chunks",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=161,
               control_schedule=control)


if __name__=="__main__":
    trials85.run(PAIRS,SHAPES)
    if sys.argv[1:] in ([],["export"]):
        trials154.check_windows(PAIRS)
