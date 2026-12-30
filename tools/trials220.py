"""Compare the the combined prefill and staged draft against the same executable on the v147 path."""
import sys

from session220 import BINARY, SHAPES, save, FLAGS
from sweep147 import plan
from trials62 import Series
import trials85
import trials147

RUNS = [
    ("agent220-cache-stage220", True, True),
    ("agent147-cache-keep220", True, False),
    ("v147-keep220", False, False),
    ("v220-stage220", False, True),
    ("v220-stage220b", False, True),
    ("v147-keep220b", False, False),
    ("agent147-cache-keep220b", True, False),
    ("agent220-cache-stage220b", True, True),
]


def reference(agent):
    return "agent147-cache-eight147" if agent else "v147-eight147"


previous = trials147.PAIRS
PAIRS = Series(220,RUNS,BINARY,previous.binary,reference,FLAGS,save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=147,
               control_schedule=plan)


if __name__=="__main__":
    trials85.run(PAIRS,SHAPES)
    if sys.argv[1:] in ([],["export"]):
        trials147.check_windows(PAIRS)
