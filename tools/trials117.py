"""Compare combined injection and normalization with the v114 control."""
from isa117 import BINARY, save
from session117 import SHAPES
from sweep76 import plan
from trials62 import Series
import trials85
import trials114

RUNS = [
    ("agent117-cache-inject117", True, True),
    ("agent114-cache-keep117", True, False),
    ("v114-keep117", False, False),
    ("v117-inject117", False, True),
    ("v117-inject117b", False, True),
    ("v114-keep117b", False, False),
    ("agent114-cache-keep117b", True, False),
    ("agent117-cache-inject117b", True, True),
]


def reference(agent):
    return "agent114-cache-mix114" if agent else "v114-mix114"


previous = trials114.PAIRS
PAIRS = Series(117,RUNS,BINARY,previous.binary,reference,("--inject-mixer",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=114,
               control_schedule=plan)


if __name__=="__main__":
    trials85.run(PAIRS,SHAPES)
