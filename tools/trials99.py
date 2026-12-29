"""Matched empty-state trials. Toggle only the four-key sparse index scorer."""
from isa99 import BINARY, save
import session85
import session89
from sweep76 import plan
from trials62 import Series
import trials85
import trials89

RUNS = [
    ("agent99-cache-index99", True, True),
    ("agent89-cache-keep99", True, False),
    ("v89-keep99", False, False),
    ("v99-index99", False, True),
    ("v99-index99b", False, True),
    ("v89-keep99b", False, False),
    ("agent89-cache-keep99b", True, False),
    ("agent99-cache-index99b", True, True),
]


def reference(agent):
    return "agent89-cache-norm89" if agent else "v89-norm89"


previous = trials89.PAIRS
PAIRS = Series(99,RUNS,BINARY,session89.BINARY,reference,("--quad-index",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=89,
               control_schedule=plan)


if __name__=="__main__":
    trials85.run(PAIRS,session85.SHAPES)