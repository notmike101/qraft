"""Check v240 panel verification and v247 prompt tiling on the two frozen independent coding histories."""
import json
import sys
from profile238 import PANEL
from runs233 import ROOT, counters, save
from qualification234 import heldout
from parity235 import verify


TILE="1ce9893759824491fb2dea28667d2f0ffa7ddb923ebea8864bbe440f46545585"


def check(case,tile=False):
    version,exe=(247,TILE) if tile else (244,PANEL)
    assert case in {"mail","batch"}
    name=f"q{version}-{case}-a"
    ctl=f"q237-{case}-a"
    folder=ROOT/name
    logs=(folder/"log.txt").read_text().splitlines()
    assert "panel_gdn_q6=1" in logs and "cold_gate=2" in logs
    if tile:
        assert "prompt_gdn_q6=1" in logs
    data=verify(name,ctl)
    assert data["sha256"]==exe and data["answers"]==4
    for turn in range(4):
        answer=f"answer-{turn}.txt"
        assert (folder/answer).read_bytes()==(ROOT/ctl/answer).read_bytes()
    def verdict(p):
        return [(r["task"],r["passed"]) for r in json.loads((p/"checks.json").read_text())]
    assert verdict(folder)==verdict(ROOT/ctl)
    runs=list(heldout(case,version,exe))
    assert len(runs)==8
    sample=counters(name)
    print(name,data["visible"],"exact",sample["min_sample_free_MiB"],"MiB free")
    return data,runs,sample


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    tile=sys.argv[1:2]==["--tile"]
    cases=sys.argv[2 if tile else 1:]
    prefix="benchmarks/v247-heldout" if tile else "benchmarks/v244"
    if cases:
        case,=cases
        check(case,tile)
    else:
        data,rows,samples=zip(*(check(k,tile) for k in ("batch","mail")))
        save(prefix+"-parity.csv",data)
        save(prefix+"-heldout.csv" if not tile else prefix+".csv",[r for pair in rows for r in pair])
        save(prefix+"-resources.csv",samples)
