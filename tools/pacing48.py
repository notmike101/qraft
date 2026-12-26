"""Add the twelve v48 fixed replies and four agent turns to the pacing audit."""
import sys

from check48 import AGENT, B, BASE, LIVE
import pacing47

FILE = B / "v48-pacing.csv"


def combined():
    old = [r for r in pacing47.read(pacing47.FILE) if r["label"] in BASE + AGENT[:1]]
    new = pacing47.read(FILE)
    assert len(old) == len(new) == 16
    assert {r["label"] for r in new} == set(LIVE + AGENT[1:])
    return old + new


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1:] == ["--export"]:
        from check48 import validate
        validate(BASE + LIVE)
        validate(AGENT, True)
        pacing47.export(LIVE + AGENT[1:], FILE)
    elif sys.argv[1:]:
        raise SystemExit("use --export only with local logs")
    pacing47.report(combined(), "v47", "v48", BASE, LIVE, AGENT)
