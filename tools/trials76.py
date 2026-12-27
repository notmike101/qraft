"""Matched empty-state trials of earlier release of residual planes during prefill."""
import session74
from session76 import BINARY
from sweep76 import save, plan
import sweep74
from trials62 import Series
import trials74

RUNS = [
    ("agent76-cache-drain76", True, True),
    ("agent74-cache-keep76", True, False),
    ("v76-keep76", False, False),
    ("v76-drain76", False, True),
    ("v76-drain76b", False, True),
    ("v76-keep76b", False, False),
    ("agent74-cache-keep76b", True, False),
    ("agent76-cache-drain76b", True, True),
]


def reference(agent):
    return "agent74-cache-six74" if agent else "v74-six74"


previous = trials74.PAIRS
PAIRS = Series(76,RUNS,BINARY,session74.BINARY,reference,("--drain-sweep",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=74,
               control_schedule=sweep74.plan)


if __name__=="__main__":
    trials74.main(PAIRS)
