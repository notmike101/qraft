"""Compare packed Q/K and eight-step unroll with the v105 control."""
from isa108 import BINARY, save
from session108 import SHAPES
from sweep76 import plan
from trials62 import Series
import trials85
import trials105

RUNS = [
    ("agent108-cache-lane108", True, True),
    ("agent105-cache-keep108", True, False),
    ("v105-keep108", False, False),
    ("v108-lane108", False, True),
    ("v108-lane108b", False, True),
    ("v105-keep108b", False, False),
    ("agent105-cache-keep108b", True, False),
    ("agent108-cache-lane108b", True, True),
]


def reference(agent):
    return "agent105-cache-taps105" if agent else "v105-taps105"


previous = trials105.PAIRS
PAIRS = Series(108,RUNS,BINARY,previous.binary,reference,("--lane-delta",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=105,
               control_schedule=plan)


if __name__=="__main__":
    trials85.run(PAIRS,SHAPES)
