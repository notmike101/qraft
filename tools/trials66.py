"""Matched independent controls for the two-row recurrent prefill experiment."""
import sys

from session66 import BINARY, save
import trials62
import trials65

RUNS = [
    ("v66-base66", False, False),
    ("v66-group66", False, True),
    ("agent66-cache-group66", True, True),
    ("agent65-cache-base66", True, False),
    ("agent65-cache-base66b", True, False),
    ("agent66-cache-group66b", True, True),
    ("v66-group66b", False, True),
    ("v66-base66b", False, False),
]


def source(agent):
    return "agent65-cache-window65" if agent else "v65-window65"


PAIRS = trials62.Series(66,RUNS,BINARY,trials65.BINARY,source,("--group-delta",),save,
                        (*trials65.PAIRS.inherited,"--route-window"))


def validate(name,agent,enabled):
    return trials62.validate(name,agent,enabled,PAIRS)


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
