"""Compare signed Q8 projection against the same executable on the v161 streaming path."""
import sys

from session169 import BINARY, SHAPES, save
from sweep147 import plan
from trials62 import Series
import trials85
import trials147
import trials161

RUNS = [
    ("agent169-cache-signed169", True, True),
    ("agent161-cache-keep169", True, False),
    ("v161-keep169", False, False),
    ("v169-signed169", False, True),
    ("v169-signed169b", False, True),
    ("v161-keep169b", False, False),
    ("agent161-cache-keep169b", True, False),
    ("agent169-cache-signed169b", True, True),
]


def reference(agent):
    return "agent161-cache-stream161" if agent else "v161-stream161"


previous = trials161.PAIRS
PAIRS = Series(169,RUNS,BINARY,previous.binary,reference,("--signed-prompt",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=161,
               control_schedule=plan)


if __name__=="__main__":
    trials85.run(PAIRS,SHAPES)
    if sys.argv[1:] in ([],["export"]):
        trials147.check_windows(PAIRS)
