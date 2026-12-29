"""Compare signed Q8 conversion against the same executable on the v131 path."""
from isa142 import BINARY, save
from session142 import SHAPES
from sweep76 import plan
from trials62 import Series
import trials85
import trials131

RUNS = [
    ("agent142-cache-signed142", True, True),
    ("agent131-cache-keep142", True, False),
    ("v131-keep142", False, False),
    ("v142-signed142", False, True),
    ("v142-signed142b", False, True),
    ("v131-keep142b", False, False),
    ("agent131-cache-keep142b", True, False),
    ("agent142-cache-signed142b", True, True),
]


def reference(agent):
    return "agent131-cache-values131" if agent else "v131-values131"


previous = trials131.PAIRS
PAIRS = Series(142,RUNS,BINARY,previous.binary,reference,("--signed-prompt",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=131,
               control_schedule=plan)


if __name__=="__main__":
    trials85.run(PAIRS,SHAPES)
