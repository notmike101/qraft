"""Compare bounded attention plus compact selection against the same executable on the v131 path."""
from isa137 import BINARY, save
from session137 import SHAPES
from sweep76 import plan
from trials62 import Series
import trials85
import trials131

RUNS = [
    ("agent137-cache-bound137", True, True),
    ("agent131-cache-keep137", True, False),
    ("v131-keep137", False, False),
    ("v137-bound137", False, True),
    ("v137-bound137b", False, True),
    ("v131-keep137b", False, False),
    ("agent131-cache-keep137b", True, False),
    ("agent137-cache-bound137b", True, True),
]


def reference(agent):
    return "agent131-cache-values131" if agent else "v131-values131"


previous = trials131.PAIRS
PAIRS = Series(137,RUNS,BINARY,previous.binary,reference,("--bounded-values","--prompt-filter"),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=131,
               control_schedule=plan)


if __name__=="__main__":
    trials85.run(PAIRS,SHAPES)
