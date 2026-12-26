"""Retrospective cost bounds only. No decisions or token data are exported."""
from collections import Counter
import csv
from contextlib import closing
import sqlite3
import sys

from opening58 import B, read, WIDTHS
from session59 import SOURCE, DRAWS, BASE, validate
from zip60 import save


def estimate(replies,turn,widths,cost):
    rows = replies[turn]
    end = len(rows) - int(turn==0)
    pos = 0
    visits = Counter()
    while pos < end:
        n, live, keep = rows[pos]
        assert live in WIDTHS and keep == min(n+1,live)
        visits[live] += 1
        pos += keep
    assert end<=pos<=len(rows) and visits==widths
    # Work backward through a completed trace. Never use this in generation.
    # The last sampling call distinguishes capped replies from EOS.
    best = [0.]*(end+1)
    rounds = [0]*(end+1)
    for i in reversed(range(end)):
        candidates = []
        for w in WIDTHS if i+8<=1536 else (1,):
            j = min(end,i+min(w,rows[i][0]+1))
            candidates.append((cost[w]+best[j],1+rounds[j]))
        best[i],rounds[i] = min(candidates)
    return round(best[0],5),rounds[0]


def export():
    with closing(sqlite3.connect(BASE.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro",uri=True)) as db:
        validate(db)
    replies = [[] for _ in range(4)]
    with DRAWS.open() as f:
        for r in csv.reader(f):
            turn, pos, n, w, keep = [int(r[i]) for i in (0,1,3,12,13)]
            assert pos==len(replies[turn]) and 0<=n<=7 and len(r)==15
            replies[turn].append((n,w,keep))
    output = []
    for turn,rows in enumerate(replies):
        group = [r for r in read(B/"v59-rounds.csv") if r["label"]==SOURCE and int(r["run"])==turn]
        widths = {int(r["width"]):int(r["rounds"]) for r in group}
        assert set(widths)==set(WIDTHS)
        for field in ("total_ms","verify_ms"):
            cost = {int(r["width"]):float(r[field])/int(r["rounds"]) for r in group}
            ms,count = estimate(replies,turn,widths,cost)
            output.append(dict(turn=turn,visible=len(rows),price=field,
                               actual_ms=round(sum(float(r[field]) for r in group),5),
                               best_modeled_ms=ms,rounds=count))
    save("bounds", output)


def check():
    output = read(B/"v60-bounds.csv")
    assert len(output)==8
    for field in ("total_ms","verify_ms"):
        data = [r for r in output if r["price"]==field]
        assert [int(r["turn"]) for r in data]==list(range(4))
        assert [int(r["visible"]) for r in data]==[1536,612,1185,1182]
        for i,r in enumerate(data):
            actual = sum(float(s[field]) for s in read(B/"v59-rounds.csv")
                         if s["label"]==SOURCE and int(s["run"])==i)
            assert abs(actual-float(r["actual_ms"]))<.00001
            assert 0<float(r["best_modeled_ms"])<=actual
        best = sum(float(r["best_modeled_ms"]) for r in data)/1000
        print(field,"modeled seconds, rounds, tok/s",round(best,4),sum(int(r["rounds"]) for r in data),
              round(4511/best,3))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("enable assertions and optionally export")
    if sys.argv[1:]:
        export()
    check()
