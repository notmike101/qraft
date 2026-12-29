"""Matched empty-state trials. Toggle only the parallel prefill selector."""
from isa103 import BINARY, save
import session85
import session89
from sweep76 import plan
from trials62 import Series
import trials85
import trials89

RUNS = [
    ("agent103-cache-select103", True, True),
    ("agent89-cache-keep103", True, False),
    ("v89-keep103", False, False),
    ("v103-select103", False, True),
    ("v103-select103b", False, True),
    ("v89-keep103b", False, False),
    ("agent89-cache-keep103b", True, False),
    ("agent103-cache-select103b", True, True),
]


def reference(agent):
    return "agent89-cache-norm89" if agent else "v89-norm89"


previous = trials89.PAIRS
PAIRS = Series(103,RUNS,BINARY,session89.BINARY,reference,("--prefill-select",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=89,
               control_schedule=plan)


if __name__=="__main__":
    trials85.run(PAIRS,session85.SHAPES)