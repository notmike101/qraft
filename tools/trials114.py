"""Compare the folded packed mixer with the v105 control."""
from isa114 import BINARY, save
from session114 import SHAPES
from sweep76 import plan
from trials62 import Series
import trials85
import trials105

RUNS = [
    ("agent114-cache-mix114", True, True),
    ("agent105-cache-keep114", True, False),
    ("v105-keep114", False, False),
    ("v114-mix114", False, True),
    ("v114-mix114b", False, True),
    ("v105-keep114b", False, False),
    ("agent105-cache-keep114b", True, False),
    ("agent114-cache-mix114b", True, True),
]


def reference(agent):
    return "agent105-cache-taps105" if agent else "v105-taps105"


previous = trials105.PAIRS
PAIRS = Series(114,RUNS,BINARY,previous.binary,reference,("--fold-mixer",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=105,
               control_schedule=plan)


if __name__=="__main__":
    trials85.run(PAIRS,SHAPES)
