"""Check v240 panel verification on the two frozen independent coding histories."""
import json
import sys
from profile238 import PANEL
from runs233 import ROOT, counters, save
from qualification234 import heldout
from parity235 import verify


def check(case):
    assert case in {"mail","batch"}
    name=f"q244-{case}-a"
    ctl=f"q237-{case}-a"
    folder=ROOT/name
    logs=(folder/"log.txt").read_text().splitlines()
    assert "panel_gdn_q6=1" in logs and "cold_gate=2" in logs
    data=verify(name,ctl)
    assert data["sha256"]==PANEL and data["answers"]==4
    for turn in range(4):
        answer=f"answer-{turn}.txt"
        assert (folder/answer).read_bytes()==(ROOT/ctl/answer).read_bytes()
    def verdict(p):
        return [(r["task"],r["passed"]) for r in json.loads((p/"checks.json").read_text())]
    assert verdict(folder)==verdict(ROOT/ctl)
    runs=list(heldout(case,244,PANEL))
    assert len(runs)==8
    sample=counters(name)
    print(name,data["visible"],"exact",sample["min_sample_free_MiB"],"MiB free")
    return data,runs,sample


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    if len(sys.argv)==2:
        check(sys.argv[1])
    else:
        data,rows,samples=zip(*(check(k) for k in ("batch","mail")))
        save("benchmarks/v244-parity.csv",data)
        save("benchmarks/v244-heldout.csv",[r for pair in rows for r in pair])
        save("benchmarks/v244-resources.csv",samples)
