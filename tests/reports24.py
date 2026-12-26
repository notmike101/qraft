"""Verify replay arithmetic, session artifacts and the long task viewer offline."""
import sys
import re
from pathlib import Path
from reports16 import Audit, dashboard, session

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from compare24 import archive,candidate,profile,live_replay
from draws24 import estimate,WIDTHS
from compare16 import signatures

if not __debug__:
    raise RuntimeError("enable assertions")

cost={w:float(7+w) for w in WIDTHS}
sample=[(.1,0,1,[.1]*7)]*40
def skips(rows):
    return estimate(rows,cost,.75,.75,4,"after",guard=True)["skipped"]
assert skips(sample[:16])==0 and skips(sample[:17])==1
assert skips(sample[:21])==4 and skips(sample[:22])==5
assert skips(sample[:16]+[(-1,0,1,[.1]*7)])==0
assert skips(sample[:16]+[(.75,0,1,[.1]*7)])==0
assert skips([(.1,7,8,[.1]*7)]*160)==0
assert estimate(sample,cost,reserve=40)["rounds"]==39
root=Path("results")
archive()
session("agent24-archive")
def viewer(name,count):
    path=root/(name+".html")
    dashboard(path)
    parser=Audit()
    text=path.read_text(encoding="utf-8")
    parser.feed(text)
    for tag,n in (("article",count),("details",4*count),("tr",5*count+(6 if count==7 else 0)),("button",count)):
        assert parser.counts[tag]==n,(tag,parser.counts)
    if count==7:
        assert "All follow-ups</td><td>21</td>" in text
    assert text.count("<th>32nd token</th>")==count
    for run in re.findall(r'<article id="run-([\w-]+)"',text):
        folder=root/run
        for line in signatures(folder,"visible_ms "):
            times=line.split()[1:]
            if len(times)>=32:
                assert f"{float(times[31])/1000:.3f} s" in text
viewer("agent24-tasks",7)
if "--gallery" not in sys.argv:
    for agent in (False,True): candidate(agent)
    profile()
    live_replay()
    session("agent24-skip")
    archive(True)
    session("agent24-preview")
    viewer("agent24-bundle",2)
    viewer("agent24-skip",2)
    for doc in ("AGENT_BENCH.md","BYPASS150.md"):
        for link in re.findall(r"\]\(([^)]+)\)",Path(doc).read_text(encoding="utf-8")):
            assert Path(link).is_file(),link
print("Validated skip limits, replay, histories, timing, links and viewer")
