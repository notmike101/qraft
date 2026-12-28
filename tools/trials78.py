"""Matched empty-state trials of two folded Q8 projections during prefill."""
import session76
import trials76
from session78 import BINARY, save
from sweep76 import plan
from trials62 import Series
import trials74

RUNS = [
    ("agent78-cache-fold78", True, True),
    ("agent76-cache-keep78", True, False),
    ("v78-keep78", False, False),
    ("v78-fold78", False, True),
    ("v78-fold78b", False, True),
    ("v78-keep78b", False, False),
    ("agent76-cache-keep78b", True, False),
    ("agent78-cache-fold78b", True, True),
]


def reference(agent):
    return "agent76-cache-drain76" if agent else "v76-drain76"


previous = trials76.PAIRS
PAIRS = Series(78,RUNS,BINARY,session76.BINARY,reference,("--fold-q8",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=76,
               control_schedule=plan)


if __name__=="__main__":
    trials74.main(PAIRS)
