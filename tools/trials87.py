"""Toggle Q6 pair launch bounds on the v85 memory and gate control."""
import session85
import trials85
from session87 import BINARY, save
from sweep76 import plan
from trials62 import Series

RUNS = [
    ("agent87-cache-blocks87", True, True),
    ("agent85-cache-keep87", True, False),
    ("v87-keep87", False, False),
    ("v87-blocks87", False, True),
    ("v87-blocks87b", False, True),
    ("v87-keep87b", False, False),
    ("agent85-cache-keep87b", True, False),
    ("agent87-cache-blocks87b", True, True),
]


def reference(agent):
    return "agent85-cache-quad85" if agent else "v85-quad85"


previous = trials85.PAIRS
PAIRS = Series(87,RUNS,BINARY,session85.BINARY,reference,("--q6-blocks",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=85,
               control_schedule=plan)


if __name__=="__main__":
    trials85.run(PAIRS,session85.SHAPES)
