"""Compare eight-chunk prefill against the same executable on the v131 path."""
import sys

from isa147 import BINARY, save
from opening58 import B, read
from session147 import SHAPES
from sweep76 import plan as control
from sweep147 import plan
from window145 import layouts
from trials62 import Series
import trials85
import trials131

RUNS = [
    ("agent147-cache-eight147", True, True),
    ("agent131-cache-keep147", True, False),
    ("v131-keep147", False, False),
    ("v147-eight147", False, True),
    ("v147-eight147b", False, True),
    ("v131-keep147b", False, False),
    ("agent131-cache-keep147b", True, False),
    ("agent147-cache-eight147b", True, True),
]


def reference(agent):
    return "agent131-cache-values131" if agent else "v131-values131"


previous = trials131.PAIRS
PAIRS = Series(147,RUNS,BINARY,previous.binary,reference,("--eight-chunks",),save,
               previous.inherited+previous.common+previous.flags,plan,reference_version=131,
               control_schedule=control)


def check_windows(series=PAIRS):
    # The first two layers always run singly. The final resident suffix
    # uses one graph per width. Partial prompt tails have distinct keys.
    settings = read(B/f"v{series.version}-settings.csv")
    for (name,agent,on),row in zip(series.runs,settings,strict=True):
        wide = "--eight-chunks" in (series.inherited + series.common + (series.flags if on else ()))
        sizes = [n for _,span in layouts(agent,wide) for n in span]
        assert sum(sizes)==(751 if agent else 585)
        assert sizes.count(1)==(1 if agent else 3)
        assert sizes.count(6)==(1 if wide else (125 if agent else 97))
        assert sizes.count(8)==((93 if agent else 72) if wide else 0)
        stop = 14 if agent else 11
        graphs = 2+(stop-1)*len(set(sizes))+(2 if agent else 1)
        assert name==row["label"] and int(row["count"])==graphs
        assert int(row["windows"])==38*(len(sizes)-sizes.count(1))


if __name__=="__main__":
    trials85.run(PAIRS,SHAPES)
    if sys.argv[1:] in ([],['export']):
        check_windows()
