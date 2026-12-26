"""Offline replay of the SQLite agent session and the shared-head measurements."""
import json
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from compare26 import audit, base, cursor, live, process, saved, traces
from progress150 import COLLECTION, collect
from suite22 import audit as check_feedback

if not __debug__:
    raise RuntimeError("Enable assertions")

root=Path("results")
cursor("agent26-cursor-live")
page=(root/"agent26-tasks.html").read_text(encoding="utf-8")
assert page.count("<article ")==8 and page.count("<details>")==34
assert "five follow-ups" in page and "three follow-ups" in page
assert "SQLite test results" in page and "No reply reached 256 tokens" in page
if "--cursor" in sys.argv:
    sys.exit(0)

audit(list(saved),sizes=saved)
entries=re.findall(r"rows=(\d+) mode=(\d+) exact=(\d+) median_us=([\d.]+)",
                   (root/"v26-head.txt").read_text(encoding="utf-8-sig"))
assert len(entries)==28
assert {(int(n),int(m)) for n,m,c,t in entries if int(c)==int(n)*7 and float(t)>0}=={
    (n,m) for n in [256,32768,49152,65536,81920,98304,248320] for m in range(4)}
traces()
assert "packedHead" in Path("profiles/v26-head.txt").read_text(encoding="utf-8-sig")
if "--pilot" in sys.argv:
    sys.exit(0)

audit(base+live)
assert len({process(k)[1]["sha256"] for k in list(saved)+live+["agent26-cursor-live"]})==1
history=(root/"progress150.html").read_text(encoding="utf-8")
data=json.loads(history.split("const data=",1)[1].split(", goal=",1)[0])
assert data==collect(len(COLLECTION))
assert any(t["tag"]=="v26-live-share" for t in data)
if "--fixed" in sys.argv:
    sys.exit(0)

audit(["agent25-multi","agent26-share"],True)
assert process("agent26-share")[1]["sha256"]==process(live[0])[1]["sha256"]
assert check_feedback("cache","agent26-share")[2]
print("Verified visible work, tool results, draft subsets, profiles, and reports.")
