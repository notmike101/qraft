"""Compare streaming verification loads against the same executable on the v147 path."""
import sys

from session161 import BINARY, SHAPES, save
from sweep147 import plan
from trials62 import Series
import trials85
import trials147

RUNS = [
    ("agent161-cache-stream161", True, True),
    ("agent147-cache-keep161", True, False),
    ("v147-keep161", False, False),
    ("v161-stream161", False, True),
    ("v161-stream161b", False, True),
    ("v147-keep161b", False, False),
    ("agent147-cache-keep161b", True, False),
    ("agent161-cache-stream161b", True, True),
]


def reference(agent):
    return "agent147-cache-eight147" if agent else "v147-eight147"


previous = trials147.PAIRS
PAIRS = Series(161,RUNS,BINARY,previous.binary,reference,("--stream-narrow",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=147,
               control_schedule=plan)


if __name__=="__main__":
    trials85.run(PAIRS,SHAPES)
    if sys.argv[1:] in ([],["export"]):
        trials147.check_windows(PAIRS)
