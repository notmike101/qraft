"""Compare three-tile routed gates with the v117 control."""
from isa121 import BINARY, save
from session121 import SHAPES
from sweep76 import plan
from trials62 import Series
import trials85
import trials117

RUNS = [
    ("agent121-cache-triple121", True, True),
    ("agent117-cache-keep121", True, False),
    ("v117-keep121", False, False),
    ("v121-triple121", False, True),
    ("v121-triple121b", False, True),
    ("v117-keep121b", False, False),
    ("agent117-cache-keep121b", True, False),
    ("agent121-cache-triple121b", True, True),
]


def reference(agent):
    return "agent117-cache-inject117" if agent else "v117-inject117"


previous = trials117.PAIRS
PAIRS = Series(121,RUNS,BINARY,previous.binary,reference,("--triple-gate",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=117,
               control_schedule=plan)


if __name__=="__main__":
    trials85.run(PAIRS,SHAPES)
