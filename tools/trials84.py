"""Preserve the completed review pair from before the fixed control failed."""
import sys

import session82
import session84
import trials62
import trials82
from session84 import BINARY, save
from sweep76 import plan
from trials62 import Series

RUNS = [
    ("agent84-cache-quad84", True, True),
    ("agent82-cache-keep84", True, False),
]


def reference(agent):
    return "agent82-cache-compact82" if agent else "v82-compact82"


previous = trials82.PAIRS
PAIRS = Series(84,RUNS,BINARY,session82.BINARY,reference,("--quad-gate",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=82,
               control_schedule=plan)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        session84.export()
        trials62.export(PAIRS)
    else:
        assert len(sys.argv)==1
    session84.check()
    trials62.check(PAIRS)
