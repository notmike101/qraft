"""Compare the compact attention, projection reuse, recurrence and streaming loads against the same executable on the v147 path."""
import sys

from session219 import BINARY, SHAPES, save, FLAGS
from sweep147 import plan
from trials62 import Series
import trials85
import trials147

RUNS = [
    ("agent219-cache-mix219", True, True),
    ("agent147-cache-keep219", True, False),
    ("v147-keep219", False, False),
    ("v219-mix219", False, True),
    ("v219-mix219b", False, True),
    ("v147-keep219b", False, False),
    ("agent147-cache-keep219b", True, False),
    ("agent219-cache-mix219b", True, True),
]


def reference(agent):
    return "agent147-cache-eight147" if agent else "v147-eight147"


previous = trials147.PAIRS
PAIRS = Series(219,RUNS,BINARY,previous.binary,reference,FLAGS,save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=147,
               control_schedule=plan)


if __name__=="__main__":
    trials85.run(PAIRS,SHAPES)
    if sys.argv[1:] in ([],["export"]):
        trials147.check_windows(PAIRS)
