"""Compare matched primary requests and check work against v222 across all cases."""
import json
import sys
from statistics import mean

from opening58 import B,read
from qualify import metrics
from session223 import FLAGS,check


def parity():
    raw = read(B/"v223-trials.csv")
    assert len(raw)==144
    seen = {}
    for version in (222,223):
        trials = read(B/f"v{version}-trials.csv")
        work = read(B/f"v{version}-work.csv")
        for r,w in zip(trials,work,strict=True):
            assert (r["label"],r["turn"])==(w["label"],w["turn"])
            if r["arm"] not in ("222","223"):
                continue
            key = r["case"],r["turn"]
            result = {k:r[k] for k in ("seed","evaluated","cached","occupied","visible","eos","rounds",
                      "proposals","accepted","rollbacks","expert_bytes","kv_bytes","output_ids_sha256",
                      "output_bytes_sha256","input_files_sha256","passed","task")}
            result.update({k:w[k] for k in ("frontier","fallbacks","expert_misses","kv_misses",
                           "capacity","protected","sweep_bytes","relocate_host","relocate_device","skips")})
            old = seen.setdefault(key,result)
            assert result==old,(key,[k for k in result if old[k]!=result[k]])
    assert len(seen)==34 and {(r["case"],r["turn"]) for r in raw if r["arm"]=="223"}==set(seen)
    print("All 34 distinct turns match v222, including proposal and miss counters")


def pairs():
    raw = read(B/"v223-trials.csv")
    work = read(B/"v223-work.csv")
    power = {r["label"]:r for r in read(B/"v223-power.csv")}
    resources = {r["label"]:r for r in read(B/"v223-resources.csv")}
    assert len(resources)==len(power)==30
    results = {}
    for case in dict.fromkeys(r["case"] for r in raw):
        group = [r for r in raw if r["case"]==case]
        arms = [r["arm"] for r in group if r["turn"]=="0"]
        assert len(arms)==2 or arms==arms[::-1]
        def runs(arm):
            for name in [r["label"] for r in group if r["arm"]==arm and r["turn"]=="0"]:
                m = metrics([r for r in group if r["label"]==name])
                result = {k:m[k] for k in ("prefill","wall","pooled","follow")}
                for k in ("draft_ms","verify_ms"):
                    result[k] = sum(float(t[k]) for t in work if t["label"]==name)
                result["rx_gb"] = int(resources[name]["sampled_rx_kib"])*1024/1e9
                result["kj"] = float(power[name]["board_kj"])
                yield result
        for arm in sorted(set(arms)-{"223"},key=int):
            matched = list(zip(runs(arm),runs("223"),strict=True))
            for k in matched[0][0]:
                sign = -1 if k in ("pooled","follow") else 1
                gains = [sign*(a[k]-b[k]) for a,b in matched]
                results.setdefault((case,arm),{})[k] = "/".join(f"{v:+.3f}" for v in gains)+f" (mean {mean(gains):+.3f})"
    for (case,arm),row in results.items():
        print(case,"vs",arm,*[k+" "+v for k,v in row.items()])


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=1:
        raise SystemExit("Run with assertions enabled and no arguments")
    check()
    opts = json.loads((B/"v223-args.json").read_bytes())
    assert opts==[*json.loads((B/"v222-args.json").read_bytes()),"--join-draft"]
    agent = (B/"v223-agent.args").read_text().splitlines()
    assert all(opts.count(k)==agent.count(k)==1 for k in FLAGS)
    assert [a for a in agent if a!="--join-draft"]==(B/"v222-agent.args").read_text().splitlines()
    parity()
    pairs()
