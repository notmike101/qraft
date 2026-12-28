"""Retain both guard failures from the original 32-route build."""
import csv
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

from opening58 import B, digest, read


BASE = Path("profiles/v84-session")
EXE = Path("build/v4-v84-session.exe")
NATIVE = Path("build/quad84/spec150.exe")
BINARY = "7db8964de2413789d9968624cf95ce4cb6517170c84e192fa179cd918c430957"


def save(name,rows):
    with (B/f"v84-{name}.csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def failure(label,log,binary=BINARY):
    def match(pattern):
        value, = re.findall(pattern,log,re.MULTILINE)
        return value
    before,after = match(r"^retire_prefill count=\d+ before=(\d+) after=(\d+)")
    free,guard = match(r"^headroom_free_bytes=(\d+) required_bytes=(\d+)")
    return dict(label=label,engine=binary,phase=match(r"^error ([^\r\n]+)"),
                prefill_ms=match(r"^prefill_ms=([.\d]+)"),load_free=match(r"^diagnostic=fresh .* free=(\d+) "),
                before=before,after=after,free=free,required=guard)


def export():
    assert digest(EXE.read_bytes())==digest(NATIVE.read_bytes())==BINARY
    uri = BASE.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        log, = [s for s, in db.execute("""SELECT s.value FROM ProcessStreams p
              JOIN StringIds s ON s.id=p.contentId WHERE s.value LIKE '%headroom_free_bytes=%'""")]
    assert "quad_gate=1" in log and "audit_prefill tokens=192574 bytes=61623680" in log
    route, = [r for r in read(B/"v82-checks.csv") if r["item"]=="routes"]
    assert digest(BASE.with_suffix(".bin").read_bytes())==route["sha256"]
    root = Path("results/v84-keep84")
    meta = json.loads((root/"identity.json").read_bytes())
    assert meta["code"] and meta["sha256"]==BINARY and "--quad-gate" not in meta["args"]
    save("failures",[failure("profiled-review",log),failure(root.name,(root/"log.txt").read_text())])


def check():
    rows = read(B/"v84-failures.csv")
    assert [(r["label"],r["phase"]) for r in rows]==[
        ("profiled-review","end headroom"),("v84-keep84","verification graph headroom")]
    for r in rows:
        assert r["engine"]==BINARY and 0<int(r["free"])<int(r["required"])==640*2**20
        assert float(r["prefill_ms"])>0 and int(r["load_free"])>=int(r["required"])
