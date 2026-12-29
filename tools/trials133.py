"""Compare four-component attention against the same executable on the v131 path."""
from isa133 import BINARY, save
from session133 import SHAPES
from sweep76 import plan
from trials62 import Series
import trials85
import trials131

RUNS = [
    ("agent133-cache-quads133", True, True),
    ("agent131-cache-keep133", True, False),
    ("v131-keep133", False, False),
    ("v133-quads133", False, True),
    ("v133-quads133b", False, True),
    ("v131-keep133b", False, False),
    ("agent131-cache-keep133b", True, False),
    ("agent133-cache-quads133b", True, True),
]


def reference(agent):
    return "agent131-cache-values131" if agent else "v131-values131"


previous = trials131.PAIRS
PAIRS = Series(133,RUNS,BINARY,previous.binary,reference,("--quad-values",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=131,
               control_schedule=plan)


if __name__=="__main__":
    trials85.run(PAIRS,SHAPES)
