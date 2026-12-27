"""Matched independent controls for the eight-head attention experiment."""
import sys

from session67 import BINARY, save
import trials62
import trials65
import trials66

RUNS = [
    ("agent66-cache-base67", True, False),
    ("agent67-cache-heads67", True, True),
    ("v67-heads67", False, True),
    ("v67-base67", False, False),
    ("v67-base67b", False, False),
    ("v67-heads67b", False, True),
    ("agent67-cache-heads67b", True, True),
    ("agent66-cache-base67b", True, False),
]


def source(agent):
    return "agent66-cache-group66" if agent else "v66-group66"


PAIRS = trials62.Series(67,RUNS,BINARY,trials66.BINARY,source,("--eight-heads",),save,
                        (*trials66.PAIRS.inherited,"--group-delta"))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("attempts",list(trials65.attempts(PAIRS)))
        trials62.export(PAIRS)
    elif len(sys.argv)==2:
        item = next(run for run in RUNS if run[0]==sys.argv[1])
        print(trials62.validate(*item,PAIRS)[0]["prefill_ms"])
        sys.exit()
    else:
        assert len(sys.argv)==1
    trials65.check(PAIRS)
