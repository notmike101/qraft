"""Split warm Nsight Systems expert timing by kernel, including no-op fill checks."""
from pathlib import Path
from statistics import median
import hashlib
import json
import sqlite3
import sys

if not __debug__:
    raise RuntimeError("Enable assertions")

for tag in sys.argv[1:]:
    path = Path("profiles") / tag
    meta = json.loads(path.with_suffix(".hash").read_text(encoding="utf-8-sig"))
    exe = Path(meta["Path"])
    assert hashlib.sha256(exe.read_bytes()).hexdigest() == meta["Hash"].lower()
    with sqlite3.connect(path.with_suffix(".sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
        cmd = db.execute("SELECT value FROM META_DATA_CAPTURE WHERE name='PROCESS_0:COMMAND'").fetchone()[0]
        assert exe.name in cmd
        print(tag, cmd)
        times = {}
        for name, ns in db.execute("""SELECT s.value,k.end-k.start FROM CUPTI_ACTIVITY_KIND_KERNEL k
                                      JOIN StringIds s ON s.id=k.shortName ORDER BY k.start"""):
            times.setdefault(name, []).append(ns)
        up = "dualRoutes" if "dualRoutes" in times else "pairedRoutes"
        for name in ("lookupBank", "loadPackedBank", up, "pairedDown", "routerDot"):
            x = times[name]
            assert len(x) == 160
            print(name, len(x), "median us", round(median(x)/1000, 3),
                  "total ms", round(sum(x)/1e6, 4), "per round ms", round(sum(x)/4e6, 4))
        grids = list(db.execute("""SELECT s.value,k.gridX,k.gridY,count(*)
                                  FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
                                  WHERE s.value IN ('pairedRoutes','dualRoutes','candidates')
                                  GROUP BY 1,2,3"""))
        print("grid and counts", grids)
        api = list(db.execute("""SELECT s.value,count(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                                JOIN StringIds s ON s.id=r.nameId
                                WHERE s.value LIKE 'cudaStreamSynchronize%' OR s.value LIKE 'cudaMemcpyAsync%'
                                GROUP BY 1"""))
        print("host calls", api)
        # These are latency buckets. One long call can fill several slots.
        loads = times["loadPackedBank"]
        for lo, hi in ((0, 10), (10, 100), (100, float("inf"))):
            bucket = [ns for ns in loads if lo*1000 <= ns < hi*1000]
            print(f"fill [{lo}, {hi}) us", len(bucket), "launches", round(sum(bucket)/1e6, 4), "ms")