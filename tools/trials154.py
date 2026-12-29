"""Compare ten-chunk prefill against the same executable on the v147 path."""
import sys

from isa154 import BINARY, save
from opening58 import B, read
from session154 import SHAPES
from sweep147 import plan as control
from sweep154 import plan
from window152 import proposed
from trials62 import Series
import trials85
import trials147

RUNS = [
    ("agent154-cache-ten154", True, True),
    ("agent147-cache-keep154", True, False),
    ("v147-keep154", False, False),
    ("v154-ten154", False, True),
    ("v154-ten154b", False, True),
    ("v147-keep154b", False, False),
    ("agent147-cache-keep154b", True, False),
    ("agent154-cache-ten154b", True, True),
]


def reference(agent):
    return "agent147-cache-eight147" if agent else "v147-eight147"


previous = trials147.PAIRS
PAIRS = Series(154,RUNS,BINARY,previous.binary,reference,("--ten-chunks",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=147,
               control_schedule=control)


def check_windows(series=PAIRS):
    # The first two layers always run singly. The final resident suffix
    # uses one graph per width. Partial prompt tails have distinct keys.
    settings = read(B/f"v{series.version}-settings.csv")
    for (name,agent,on),row in zip(series.runs,settings,strict=True):
        sizes = [n for _,span in proposed(agent,on) for n in span]
        assert sum(sizes)==(751 if agent else 585)
        assert sizes.count(1)==(1 if on or agent else 3)
        assert sizes.count(6)==int(not on)
        assert sizes.count(8)==((10 if agent else 8) if on else (93 if agent else 72))
        assert sizes.count(10)==((67 if agent else 52) if on else 0)
        stop = 14 if agent else 11
        graphs = 2+(stop-1)*len(set(sizes))+(2 if agent else 1)
        assert name==row["label"] and int(row["count"])==graphs
        assert int(row["windows"])==38*(len(sizes)-sizes.count(1))


if __name__=="__main__":
    trials85.run(PAIRS,SHAPES)
    if sys.argv[1:] in ([],['export']):
        check_windows()
