"""Check equivalent work across fixed sessions and live long-context experiments."""
from pathlib import Path
import csv
import hashlib
import json
import re
import statistics
import sys

P = Path("results")


def process(label):
    folder = P/label
    record = json.loads((folder/"identity.json").read_text())
    assert record["code"] == 0 and "--profile" not in record["args"]
    assert record["sha256"] == hashlib.sha256(Path(record["args"][0]).read_bytes()).hexdigest()
    return folder,record


def signatures(folder,keys):
    return [x for x in (folder/"log.txt").read_text().splitlines() if x.startswith(keys)]


def fixed():
    for name, arms in (
        ("saved", [["v16-base","v16-base2"],["v16-gqa","v16-gqa2"]]),
        ("fresh", [[f"v4-v14-dual-{c}" for c in "ab"],[f"v4-v16-group-{c}" for c in "ab"]])):
        ref = None
        for group in arms:
            combined = []
            seconds = []
            for label in group:
                folder,meta = process(label)
                keys = ("generated_ids ","widths ","prompt_ids ","diagnostic_fixture=",
                        "cached=","kv_misses=","bank_steps=","expert_cache ")
                sig = (signatures(folder,keys),(folder/"out.txt").read_bytes())
                if ref is None:
                    ref = sig
                assert sig==ref,label
                assert ("--group-draft" in meta["args"])==(group==arms[1])
                if name=="fresh":
                    ms, = signatures(folder,"prefill_ms=")
                    seconds.append(float(ms.split("=")[1])/1000)
                with (folder/"timings.csv").open() as f:
                    part = list(csv.DictReader(f))
                assert len(part)==6 and all(int(r["eos"]) for r in part)
                combined.extend(part)
            def total(key):
                return sum(float(r[key]) for r in combined)
            def weighted(key):
                return sum(float(r[key])*int(r["rounds"]) for r in combined)/total("rounds")
            pooled=1000*(total("visible")-len(combined))/total("visible_ms")
            print(name,group,"matching token IDs, bytes, width counts, bank and KV requests")
            print("rounds",total("rounds"),"draft",round(weighted("draft_ms"),5),
                  "verify",round(weighted("verify_ms"),5),"pooled",round(pooled,6),
                  "mean prefill",statistics.mean(seconds) if seconds else None)
    rows = [re.fullmatch(r"width=(\d+) arm=(\d+) ms=([.0-9]+)",x) for x in
            (P/"v16-scales.log").read_text().splitlines() if x.startswith("width=")]
    for width in [2,4,8]:
        times = [[float(x[3]) for x in rows if int(x[1])==width and int(x[2])==arm] for arm in [0,1]]
        assert list(map(len,times))==[4,4]
        print("scales",width,"median baseline and candidate",*(statistics.median(t) for t in times))


def agent(labels):
    reference = None
    baseline = None
    if len(labels)<2:
        raise ValueError("provide a baseline and at least one candidate")
    for label in labels:
        folder,meta = process(label)
        root = Path(meta["args"][meta["args"].index("--agent-session")+1])
        hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob("*.txt")}
        checks = json.loads((folder/"checks.json").read_text())
        assert len(checks)==4 and len(hashes)>4,label
        for check in checks:
            check.pop("tool_ms",None)
        sig = (hashes,checks,(folder/"out.txt").read_bytes(),signatures(folder,(
            "generated_ids ","widths ","cached=","agent_done=","history_group=")))
        assert len(signatures(folder,"generated_ids "))==len(signatures(folder,"widths "))==4
        if reference is None:
            reference = sig
        assert reference==sig,label
        data = json.loads((folder/"agent.json").read_text())
        turns = data["turns"]
        assert len(turns)==4 and hashes==data["prompt_sha256"]
        assert data["name"]==label
        assert sum(t["visible"] for t in turns)==data["all_visible"]
        assert sum(t["expert_bytes"] for t in turns)==data["demand_expert_bytes"]
        assert sum(t.get("kv_bytes",0) for t in turns)==data.get("kv_fill_bytes",0)
        known = [int(line.split()[0].split("=")[1]) for line in signatures(folder,"known_rows=")]
        if "--known-input" in meta["args"]:
            expected = [(t["input"]-t["cached"]-1)//8*8 for t in turns[1:]]
            assert known==[x for x in expected if x>0]
        print(label,"matching input hashes, checks, token IDs, bytes, widths and frontiers")
        print("bulk", known,"follow-up ms",[round(t["ttft_ms"],2) for t in turns[1:]],
              "visible rates",[round(t["visible_tps"],2) for t in turns])
        print("pooled",data["pooled_visible_tps"],"visible",data["all_visible"],"wall",data["wall_s"])
        print("expert bytes",data["demand_expert_bytes"],"KV bytes",data.get("kv_fill_bytes",0),
              "relocation",data["relocation_bytes"],"min free",data["min_reported_free_MiB"])

        metrics = dict(prefill_s=data["prefill_s"],visible_tps=data["pooled_visible_tps"],
                       wall_s=data["wall_s"],median_ttft_ms=data["followup_ttft_median_ms"],
                       wait_s=sum(t["ttft_ms"] for t in turns[1:])/1000,
                       followup_s=sum(t["last_ms"] for t in turns[1:])/1000,
                       fill_GB=(data["demand_expert_bytes"]+data.get("kv_fill_bytes",0))/1e9)
        if baseline is None:
            baseline = metrics
        print("measurements", {k:round(v,4) for k,v in metrics.items()})
        print("change % vs",labels[0],{k:round(100*(v/baseline[k]-1),2)
              for k,v in metrics.items() if baseline[k]})


if __name__=="__main__":
    if not __debug__:
        raise ValueError("enable assertions")
    if len(sys.argv)>1:
        agent(sys.argv[1:])
    else:
        fixed()
