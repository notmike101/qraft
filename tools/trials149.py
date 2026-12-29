"""Compare signed Q8 projection against the same executable on the v147 path."""
import sys

from session149 import BINARY, SHAPES, save
from sweep147 import plan
from trials62 import Series
import trials85
import trials147

RUNS = [
    ("agent149-cache-signed149", True, True),
    ("agent147-cache-keep149", True, False),
    ("v147-keep149", False, False),
    ("v149-signed149", False, True),
    ("v149-signed149b", False, True),
    ("v147-keep149b", False, False),
    ("agent147-cache-keep149b", True, False),
    ("agent149-cache-signed149b", True, True),
]


def reference(agent):
    return "agent147-cache-eight147" if agent else "v147-eight147"


previous = trials147.PAIRS
PAIRS = Series(149,RUNS,BINARY,previous.binary,reference,("--signed-prompt",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=147,
               control_schedule=plan)


if __name__=="__main__":
    trials85.run(PAIRS,SHAPES)
    if sys.argv[1:] in ([],["export"]):
        trials147.check_windows(PAIRS)
