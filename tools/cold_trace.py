"""Measure each routed layer from lookup to down in a saved-prefix Nsight Systems trace."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import sqlite3
import sys

from check44 import MODES
from panel_trace import active


def trace(tag, mode):
    p = Path("profiles") / tag
    meta = json.loads(p.with_suffix(".hash").read_text(encoding="utf-8-sig"))
    exe = Path(meta["Path"])
    digest = hashlib.sha256(exe.read_bytes()).hexdigest()
    assert digest == meta["Hash"].lower()
    args = json.loads(p.with_suffix(".args").read_text(encoding="utf-8-sig"))
    for flag in ("--cold-gate", "--cold-separate"):
        assert args.count(flag) == int(flag == MODES[mode])
        if flag in args:
            args.remove(flag)
    assert args[args.index("--vocab")+1] == "32768"
    assert args[args.index("--width-ms")+1] == "1000,0,1000,0,1000,1"
    assert "--fresh" not in args and "--panel-down" in args and "--route-panel" in args
    db = sqlite3.connect(p.with_suffix(".sqlite").resolve().as_uri()+"?mode=ro", uri=True)
    try:
        cmd = db.execute("select value from META_DATA_CAPTURE where name='PROCESS_0:COMMAND'").fetchone()[0]
        assert exe.name in cmd
        rows = list(db.execute("""select s.value, k.start, k.end, k.gridX, k.gridZ, k.registersPerThread
             from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName order by k.start"""))
    finally:
        db.close()
    counts = Counter(r[0] for r in rows)
    assert counts["tileHead"] == 4 and all(x[3]*16 == 248320 for x in rows if x[0]=="tileHead")
    assert counts["lookupBank"] == counts["tiledGate"] == counts["panelDown"] == 160
    assert counts["coldGate"] == (0 if mode=="ref" else 160)
    assert counts["copyPlanes"] == 160*{"ref":2,"fuse":0,"split":1}[mode]
    print(tag, digest)
    print("saved 150000, four rounds of eight, draft rows 32768, target rows 248320")
    print(len(rows), "kernels, total span ms", round((max(r[2] for r in rows)-rows[0][1])/1e6,5))
    for symbol in ("lookupBank", "copyPlanes", "coldGate", "tiledGate", "panelDown"):
        regs = sorted({(r[3],r[4],r[5]) for r in rows if r[0]==symbol})
        if regs:
            print(symbol, "calls", counts[symbol], "gridX gridZ registers", regs)
    groups = []
    for name, a, b, x, z, regs in rows:
        if name == "lookupBank":
            groups.append({"lookup":[(a,b)], "copy":[], "miss":[], "gate":[], "down":[]})
        if not groups:
            continue
        g = groups[-1]
        if name == "copyPlanes":
            g["copy"].append((a,b))
        elif name == "coldGate":
            g["miss"].append((a,b))
        elif name == "tiledGate":
            g["gate"].append((a,b))
        elif name == "panelDown":
            g["down"].append((a,b))
    totals = Counter()
    for g in groups:
        assert len(g["gate"]) == len(g["down"]) == 1
        assert len(g["miss"]) == int(mode != "ref")
        assert len(g["copy"]) == {"ref":2,"split":1,"fuse":0}[mode]
        begin, end = g["lookup"][0][0], g["down"][0][0]
        side = g["copy"]+g["miss"]
        gate = g["gate"]
        assert all(begin<=a<=b<=end for a,b in side+gate)
        totals["lookup"] += active(g["lookup"])
        totals["copy"] += active(g["copy"])
        totals["cold_gate"] += active(g["miss"])
        totals["main_gate"] += active(gate)
        totals["fill_path"] += active(side)
        totals["overlap_with_main"] += active(gate)+active(side)-active(gate+side)
        totals["fill_path_alone"] += active(gate+side)-active(gate)
        totals["lookup_to_down_start"] += end-begin
        totals["down"] += active(g["down"])
    print("region summed_ms")
    for k, v in totals.items():
        print(k, round(v/1e6, 5))
    print()
    return digest, args


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    names = sys.argv[1:] or [f"v44-{key}32" for key in MODES]
    baseline = None
    for mode, tag in zip(MODES, names, strict=True):
        identity = trace(tag, mode)
        if baseline is None:
            baseline = identity
        assert identity == baseline
