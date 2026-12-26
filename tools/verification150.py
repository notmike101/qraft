"""Pair blockcost timings with their own offline acceptance and Systems evidence."""
import csv
import hashlib
import json
import re
import sqlite3
import statistics
import sys
from pathlib import Path

with Path("results/v5-blockroof.csv").open() as f:
    budget = {int(r["width"]): float(r["max_ms_for_goal"]) for r in csv.DictReader(f)
              if float(r["draft_T"])==0.0}

def report(tag):
    log = Path("results",tag+".log").read_text(encoding="utf-8-sig")
    assert 'diagnostic_fixture=read tokens=150000 checksum=12548704799124801328' in log
    print(tag)
    for width in (2,4,8):
        times=[]
        for arm in (0,1):
            assert f"exact b={width} logits=3973120 arm={arm}" in log
            times.append([float(x) for x in re.findall(fr"width={width} arm={arm} ms=([0-9.]+)",log)])
        assert len(times[0])==len(times[1])==4
        assert re.findall(fr"width={width} arm=(\d)",log)==list('01100110')
        a,b=map(statistics.median,times)
        print(f"width {width} A {a:.4f} B {b:.4f} ms, reduction {100*(1-b/a):.2f}%, "
              f"budget {budget[width]:.4f} ms incl. draft, "
              f"perfect-draft cost-free ceiling on median {1000*width/b:.2f} tok/s")
    path=Path("profiles",tag+".sqlite")
    db=sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)
    cmd=db.execute("select value from META_DATA_CAPTURE where name='PROCESS_0:COMMAND'").fetchone()[0]
    assert cmd.replace(chr(92),"/").endswith("blockcost.exe")
    h=json.loads(path.with_suffix(".hash").read_text(encoding="utf-8-sig"))["Hash"].lower()
    exe=Path("build",tag+".exe")
    assert hashlib.sha256(exe.read_bytes()).hexdigest()==h
    rows=db.execute("select s.value,count(*),sum(k.end-k.start)*1e-6 from CUPTI_ACTIVITY_KIND_KERNEL k "
                    "join StringIds s on s.id=k.shortName group by 1 order by 3 desc").fetchall()
    assert dict((name,n) for name,n,_ in rows)["expand"]==1
    span=db.execute("select (max(end)-min(start))*1e-6 from CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
    print(f"Systems single width-4 graph, {sum(n for _,n,_ in rows)} kernels, window {span:.4f} ms")
    for name,n,ms in rows[:12]:
        print(f"{name:<24} {n:4d} {ms:9.4f} ms")
    db.close()

for tag in sys.argv[1:]:
    report(tag)
