"""Compare four-stage signed Q8 projection against the same executable on the v147 path."""
import sys

from session179 import BINARY, SHAPES, save
from sweep147 import plan
from trials62 import Series
import trials85
import trials147

RUNS = [
    ("agent179-cache-parity179", True, True),
    ("agent147-cache-keep179", True, False),
    ("v147-keep179", False, False),
    ("v179-parity179", False, True),
    ("v179-parity179b", False, True),
    ("v147-keep179b", False, False),
    ("agent147-cache-keep179b", True, False),
    ("agent179-cache-parity179b", True, True),
]


def reference(agent):
    return "agent147-cache-eight147" if agent else "v147-eight147"


previous = trials147.PAIRS
PAIRS = Series(179,RUNS,BINARY,previous.binary,reference,("--parity-prompt",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=147,
               control_schedule=plan)


if __name__=="__main__":
    trials85.run(PAIRS,SHAPES)
    if sys.argv[1:] in ([],["export"]):
        trials147.check_windows(PAIRS)
