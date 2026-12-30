"""Compare one Q6 panel start with v237, or validate and publish all eight."""
from statistics import mean
import sys
from parity235 import verify
from runs233 import ROOT, save, summarize, counters

ORDER = [
    "panel240-fixed-a",
    "base240-fixed-a",
    "base240-cache-a",
    "panel240-cache-a",
    "panel240-cache-b",
    "base240-cache-b",
    "base240-fixed-b",
    "panel240-fixed-b"
]


def check(label):
    variant,case,_=label.split("-")
    assert label in ORDER
    flag=int(variant=="panel240")
    logs=(ROOT/label/"log.txt").read_text().splitlines()
    assert [s for s in logs if s.startswith("panel_gdn_q6=")]==[f"panel_gdn_q6={flag}"]
    assert "pack_mix=1 pack_output=1 warp_combine=1" in logs
    reference=f"q237-{case}-a"
    return verify(label,reference)


def export_pairs(version,order,validate,candidate):
    parity=[validate(k) for k in order]
    assert len({r["sha256"] for r in parity})==1
    fixed,turns=[],[]
    starts=[summarize(k,fixed,turns) for k in order]
    resources=[counters(k) for k in order]
    for family in ("fixed","cache"):
        assert len({r["prompt"] for r in starts if family in r["name"]})==1
        for variant in ("base",candidate):
            pair=[r for r in starts if r["name"].startswith(variant+str(version)+"-"+family)]
            replies=6 if family=="fixed" else 4
            assert len(pair)==2 and all(r["checks"]==4 for r in pair if family=="cache")
            pooled=sum(r["visible"]-replies for r in pair)/sum(r["seconds"] for r in pair)
            print(family,variant,"prefill",mean(float(r["prefill_s"]) for r in pair),
                  "pooled",pooled,"min",min(r["min_reply_tps"] for r in pair),
                  "wall",mean(r["wall_s"] for r in pair))
    for kind,rows in (("parity",parity),("fixed",fixed),("review",turns),("starts",starts),("resources",resources)):
        save(f"benchmarks/v{version}-{kind}.csv",rows)


def compare():
    export_pairs(240,ORDER,check,"panel")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    if len(sys.argv)==2:
        label=sys.argv[1]
        print("matched visible",check(label)["visible"])
        r=summarize(label,[],[])
        print("prefill",r["prefill_s"],"pooled",r["pooled_tps"],"follow",r["followup_tps"],
              "free MiB",counters(label)["min_sample_free_MiB"])
    else:
        compare()
