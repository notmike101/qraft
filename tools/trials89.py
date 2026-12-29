"""Toggle packed normalization on the v85 memory and gate control."""
import session85
import trials85
from session89 import BINARY, save
from sweep76 import plan
from trials62 import Series

RUNS = [
    ("agent89-cache-norm89", True, True),
    ("agent85-cache-keep89", True, False),
    ("v89-keep89", False, False),
    ("v89-norm89", False, True),
    ("v89-norm89b", False, True),
    ("v89-keep89b", False, False),
    ("agent85-cache-keep89b", True, False),
    ("agent89-cache-norm89b", True, True),
]


def reference(agent):
    return "agent85-cache-quad85" if agent else "v85-quad85"


previous = trials85.PAIRS
PAIRS = Series(89,RUNS,BINARY,session85.BINARY,reference,("--pack-norm",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=85,
               control_schedule=plan)


if __name__=="__main__":
    trials85.run(PAIRS,session85.SHAPES)
