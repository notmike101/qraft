"""Compare combined prefill reuse against the same executable on the v147 path."""
import sys

from session192 import BINARY, SHAPES, save
from sweep147 import plan
from trials62 import Series
import trials85
import trials147

RUNS = [
    ("agent192-cache-reuse192", True, True),
    ("agent147-cache-keep192", True, False),
    ("v147-keep192", False, False),
    ("v192-reuse192", False, True),
    ("v192-reuse192b", False, True),
    ("v147-keep192b", False, False),
    ("agent147-cache-keep192b", True, False),
    ("agent192-cache-reuse192b", True, True),
]


def reference(agent):
    return "agent147-cache-eight147" if agent else "v147-eight147"


previous = trials147.PAIRS
PAIRS = Series(192,RUNS,BINARY,previous.binary,reference,("--reuse-prefill",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=147,
               control_schedule=plan)


if __name__=="__main__":
    trials85.run(PAIRS,SHAPES)
    if sys.argv[1:] in ([],["export"]):
        trials147.check_windows(PAIRS)
