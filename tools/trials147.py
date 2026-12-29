"""Compare eight-chunk prefill against the same executable on the v131 path."""
from isa147 import BINARY, save
from session147 import SHAPES
from sweep76 import plan as control
from sweep147 import plan
from trials62 import Series
import trials85
import trials131

RUNS = [
    ("agent147-cache-eight147", True, True),
    ("agent131-cache-keep147", True, False),
    ("v131-keep147", False, False),
    ("v147-eight147", False, True),
    ("v147-eight147b", False, True),
    ("v131-keep147b", False, False),
    ("agent131-cache-keep147b", True, False),
    ("agent147-cache-eight147b", True, True),
]


def reference(agent):
    return "agent131-cache-values131" if agent else "v131-values131"


previous = trials131.PAIRS
PAIRS = Series(147,RUNS,BINARY,previous.binary,reference,("--eight-chunks",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=131,
               control_schedule=control)


if __name__=="__main__":
    trials85.run(PAIRS,SHAPES)
