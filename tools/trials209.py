"""Compare the two paired expert kernels against the same executable on the v147 path."""
import sys

from session209 import BINARY, SHAPES, save
from sweep147 import plan
from trials62 import Series
import trials85
import trials147

RUNS = [
    ("agent209-cache-paired209", True, True),
    ("agent147-cache-keep209", True, False),
    ("v147-keep209", False, False),
    ("v209-paired209", False, True),
    ("v209-paired209b", False, True),
    ("v147-keep209b", False, False),
    ("agent147-cache-keep209b", True, False),
    ("agent209-cache-paired209b", True, True),
]


def reference(agent):
    return "agent147-cache-eight147" if agent else "v147-eight147"


previous = trials147.PAIRS
PAIRS = Series(209,RUNS,BINARY,previous.binary,reference,("--paired-experts",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=147,
               control_schedule=plan,flag_value="both")


if __name__=="__main__":
    trials85.run(PAIRS,SHAPES)
    if sys.argv[1:] in ([],["export"]):
        trials147.check_windows(PAIRS)
