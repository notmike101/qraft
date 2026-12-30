"""Independent checks on published v222 timing, parity, copy traffic and controls."""
import json
from statistics import mean
import sys

from opening58 import B,read
from qualify import metrics
import session222


def public_args():
    opts = json.loads((B/"v222-args.json").read_bytes())
    assert opts==[*json.loads((B/"v220-args.json").read_bytes()),"--sweep-tail"]
    agent = (B/"v222-agent.args").read_text().splitlines()
    assert agent.count("--sweep-tail")==1
    assert [arg for arg in agent if arg!="--sweep-tail"]==(B/"v220-agent.args").read_text().splitlines()
    assert all(opts.count(arg)==agent.count(arg)==1 for arg in session222.FLAGS)


def parity():
    # v222 alters prefill placement only. Compare all decode work to the
    # staged control, including the older seven-case v221 qualification.
    seen = {}
    for v in (221,222):
        trials = read(B/f"v{v}-trials.csv")
        work = read(B/f"v{v}-work.csv")
        assert len(trials)==(156 if v==221 else 176)
        for t,w in zip(trials,work,strict=True):
            assert (t["label"],t["turn"])==(w["label"],w["turn"])
            if t["arm"] not in ("220","222"):
                continue
            key = t["case"],t["turn"]
            fields = {k:t[k] for k in ("seed","evaluated","cached","occupied","visible","eos","rounds",
                      "proposals","accepted","rollbacks","expert_bytes","kv_bytes","output_ids_sha256",
                      "output_bytes_sha256","input_files_sha256","passed","task")}
            fields.update({k:w[k] for k in ("frontier","fallbacks","expert_misses","kv_misses",
                           "capacity","protected","sweep_bytes","relocate_host","relocate_device","skips")})
            old = seen.setdefault(key,fields)
            assert fields==old,(key,[k for k in fields if old[k]!=fields[k]])
    assert len(seen)==34
    print("Matched outputs and decode counters across",len(seen),"distinct turns")


def compare():
    trials = read(B/"v222-trials.csv")
    resources = {r["label"]:r for r in read(B/"v222-resources.csv")}
    power = {r["label"]:r for r in read(B/"v222-power.csv")}
    assert len(resources)==len(power)==36
    for case in dict.fromkeys(r["case"] for r in trials):
        group = [r for r in trials if r["case"]==case]
        arms = [r["arm"] for r in group if r["turn"]=="0"]
        assert arms==arms[::-1]
        def summaries(arm):
            names = [r["label"] for r in group if r["arm"]==arm and r["turn"]=="0"]
            assert len(names)==2
            for name in names:
                yield dict(**metrics([r for r in group if r["label"]==name]),
                           rx_gb=int(resources[name]["sampled_rx_kib"])*1024/1e9,
                           board_kj=float(power[name]["board_kj"]))
        for arm in sorted(set(arms)-{"222"},key=int):
            pairs = list(zip(summaries(arm),summaries("222"),strict=True))
            text = []
            for k in ("prefill","wall","rx_gb","board_kj","pooled","follow"):
                direction = -1 if k in ("pooled","follow") else 1
                gains = [direction*(a[k]-b[k]) for a,b in pairs]
                text.append(f"{k} {gains[0]:+.3f}/{gains[1]:+.3f} mean {mean(gains):+.3f}")
            print(case,"vs",arm,*text)


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=1:
        raise SystemExit("Run without arguments, with assertions enabled")
    public_args()
    session222.check()
    parity()
    compare()
