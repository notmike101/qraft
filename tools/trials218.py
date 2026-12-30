"""Compare the combined recurrent and expert paths against the same executable on the v147 path."""
import sys

from session218 import BINARY, SHAPES, save, FLAGS, MODE
from sweep147 import plan
from trials62 import Series
import trials85
import trials147

RUNS = [
    ("agent218-cache-combo218", True, True),
    ("agent147-cache-keep218", True, False),
    ("v147-keep218", False, False),
    ("v218-combo218", False, True),
    ("v218-combo218b", False, True),
    ("v147-keep218b", False, False),
    ("agent147-cache-keep218b", True, False),
    ("agent218-cache-combo218b", True, True),
]


def reference(agent):
    return "agent147-cache-eight147" if agent else "v147-eight147"


previous = trials147.PAIRS
PAIRS = Series(218,RUNS,BINARY,previous.binary,reference,FLAGS,save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=147,
               control_schedule=plan,flag_value=MODE)


if __name__=="__main__":
    trials85.run(PAIRS,SHAPES)
    if sys.argv[1:] in ([],["export"]):
        trials147.check_windows(PAIRS)
