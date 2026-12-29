"""Compare paired attention values against the same executable on the v117 path."""
from isa131 import BINARY, save
from session131 import SHAPES
from sweep76 import plan
from trials62 import Series
import trials85
import trials117

RUNS = [
    ("agent131-cache-values131", True, True),
    ("agent117-cache-keep131", True, False),
    ("v117-keep131", False, False),
    ("v131-values131", False, True),
    ("v131-values131b", False, True),
    ("v117-keep131b", False, False),
    ("agent117-cache-keep131b", True, False),
    ("agent131-cache-values131b", True, True),
]


def reference(agent):
    return "agent117-cache-inject117" if agent else "v117-inject117"


previous = trials117.PAIRS
PAIRS = Series(131,RUNS,BINARY,previous.binary,reference,("--pair-values",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=117,
               control_schedule=plan)


if __name__=="__main__":
    trials85.run(PAIRS,SHAPES)
