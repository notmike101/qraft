"""Compare permuted Q6_K gate stores and down reductions with the v105 control."""
from isa112 import BINARY, save
from session112 import SHAPES
from sweep76 import plan
from trials62 import Series
import trials85
import trials105

RUNS = [
    ("agent112-cache-fold112", True, True),
    ("agent105-cache-keep112", True, False),
    ("v105-keep112", False, False),
    ("v112-fold112", False, True),
    ("v112-fold112b", False, True),
    ("v105-keep112b", False, False),
    ("agent105-cache-keep112b", True, False),
    ("agent112-cache-fold112b", True, True),
]


def reference(agent):
    return "agent105-cache-taps105" if agent else "v105-taps105"


previous = trials105.PAIRS
PAIRS = Series(112,RUNS,BINARY,previous.binary,reference,("--fold-q6",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=105,
               control_schedule=plan)


if __name__=="__main__":
    trials85.run(PAIRS,SHAPES)
