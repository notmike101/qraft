"""Add the twelve v49 fixed replies and four agent turns to the pacing audit."""
import sys

from check49 import AGENT, B, BASE, LIVE
import pacing47

FILE = B / "v49-pacing.csv"


def combined():
    old = [r for r in pacing47.read(B / "v48-pacing.csv") if r["label"] in BASE + AGENT[:1]]
    new = pacing47.read(FILE)
    assert len(old) == len(new) == 16
    assert {r["label"] for r in new} == set(LIVE + AGENT[1:])
    return old + new


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1:] == ["--export"]:
        from check49 import validate
        validate(BASE + LIVE)
        validate(AGENT, True)
        pacing47.export(LIVE + AGENT[1:], FILE)
    elif sys.argv[1:]:
        raise SystemExit("use --export only with local logs")
    pacing47.report(combined(), "v48", "v49", BASE, LIVE, AGENT)
