"""Compare bounded attention plus compact selection against the same executable on the v147 path."""
import sys

from session148 import BINARY, SHAPES, save
from sweep147 import plan
from trials62 import Series
import trials85
import trials147

RUNS = [
    ("agent148-cache-bound148", True, True),
    ("agent147-cache-keep148", True, False),
    ("v147-keep148", False, False),
    ("v148-bound148", False, True),
    ("v148-bound148b", False, True),
    ("v147-keep148b", False, False),
    ("agent147-cache-keep148b", True, False),
    ("agent148-cache-bound148b", True, True),
]


def reference(agent):
    return "agent147-cache-eight147" if agent else "v147-eight147"


previous = trials147.PAIRS
PAIRS = Series(148,RUNS,BINARY,previous.binary,reference,("--bounded-values","--prompt-filter"),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=147,
               control_schedule=plan)


if __name__=="__main__":
    trials85.run(PAIRS,SHAPES)
    if sys.argv[1:] in ([],["export"]):
        trials147.check_windows(PAIRS)
