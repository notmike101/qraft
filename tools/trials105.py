"""Matched empty-state trials. Toggle only the parallel recurrent preparation."""
from isa105 import BINARY, save
import session85
import session89
from sweep76 import plan
from trials62 import Series
import trials85
import trials89

RUNS = [
    ("agent105-cache-taps105", True, True),
    ("agent89-cache-keep105", True, False),
    ("v89-keep105", False, False),
    ("v105-taps105", False, True),
    ("v105-taps105b", False, True),
    ("v89-keep105b", False, False),
    ("agent89-cache-keep105b", True, False),
    ("agent105-cache-taps105b", True, True),
]


def reference(agent):
    return "agent89-cache-norm89" if agent else "v89-norm89"


previous = trials89.PAIRS
PAIRS = Series(105,RUNS,BINARY,session89.BINARY,reference,("--prompt-taps",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=89,
               control_schedule=plan)


if __name__=="__main__":
    trials85.run(PAIRS,session85.SHAPES)