"""Compare signed Q8 and compact attention against the same executable on the v131 path."""
from session143 import BINARY, SHAPES, save
from sweep76 import plan
from trials62 import Series
import trials85
import trials131

RUNS = [
    ("agent143-cache-joint143", True, True),
    ("agent131-cache-keep143", True, False),
    ("v131-keep143", False, False),
    ("v143-joint143", False, True),
    ("v143-joint143b", False, True),
    ("v131-keep143b", False, False),
    ("agent131-cache-keep143b", True, False),
    ("agent143-cache-joint143b", True, True),
]


def reference(agent):
    return "agent131-cache-values131" if agent else "v131-values131"


previous = trials131.PAIRS
PAIRS = Series(143,RUNS,BINARY,previous.binary,reference,("--signed-prompt","--bounded-values","--prompt-filter"),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=131,
               control_schedule=plan)


if __name__=="__main__":
    trials85.run(PAIRS,SHAPES)
