"""Reconcile the two Q8 switch settings against the v57 reproductions."""
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
from statistics import median
import sys

from opening58 import AGENT, B, FIXED, WIDTHS, controls, process, read, signatures, write

CASES = [(FIXED,"v58-on"), (FIXED,"v58-off"), (AGENT,"agent57-cache-off58"), (AGENT,"agent58-cache-on58")]
SHA = "5383b84ea7080fd411ab6f06e502d42906cdf465a7cb04b0147d720e8f23b4a5"


def hardware(name, first):
    root, meta = process(name)
    start = datetime.fromisoformat(meta["started"])
    host = read(root/"host.csv")
    memory = read(root/"wddm.csv")
    device = read(root/"gpu.csv")
    gpu = []
    for row in device:
        stamp,used,busy,temp,power,mhz,_,gen,lanes = row.values()
        elapsed = (datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f")-start).total_seconds()
        gpu.append((elapsed,*map(float,(used,busy,temp,power,mhz,gen,lanes))))
    peak = lambda data,key: max(int(r[key]) for r in data)
    assert peak(memory,"dedicated")>0
    metrics = dict(label=name, max_dedicated=peak(memory,"dedicated"), max_shared=peak(memory,"shared"),
                   max_working_set=peak(host,"working_set"), max_private=peak(host,"private_bytes"),
                   min_available=min(int(r["system_available"]) for r in host))
    # These are host sample windows. Avoid boundaries and the shutdown period.
    load = first["load_ms"]/1000
    pre = first["prefill_ms"]/1000
    for phase,begin,end in (("prefill",load+2,load+pre-1),("first_reply",load+first["ttft_ms"]/1000+.15,load+first["last_ms"]/1000-.10)):
        h = [r for r in host if begin<=float(r["seconds"])<=end]
        g = [r for r in gpu if begin<=r[0]<=end]
        assert len(g)>=1 and len(h)>=2
        def delta(k):
            return float(h[-1][k])-float(h[0][k])
        def link(k):
            return [int(r[k]) for r in h if r[k]]
        yield dict(**metrics, phase=phase, gpu_samples=len(g), host_samples=len(h),
                   cpu_cores=round(delta("cpu_seconds")/delta("seconds"),3),
                   gpu_pct=median(x[2] for x in g), max_temp_c=max(x[3] for x in g),
                   power_w=round(median(x[4] for x in g),2), sm_mhz=median(x[5] for x in g),
                   link="|".join(sorted({f"{int(x[6])}x{int(x[7])}" for x in g if x[2]>0})),
                   rx_kibs=median(link("gpu_rx_KiBs")), tx_kibs=median(link("gpu_tx_KiBs")),
                   max_rx_kibs=max(link("gpu_rx_KiBs")), max_tx_kibs=max(link("gpu_tx_KiBs")))


def export():
    def hashes(key):
        data = json.loads(Path("results/v58-"+key+".json").read_text(encoding="utf-8-sig"))
        return {Path(r["Path"]).name:r["Hash"].lower() for r in data}
    modules = hashes("loaded")
    assert modules==hashes("candidate-loaded")
    write("artifacts",[dict(file=k,sha256=v) for k,v in {**hashes("files"),**modules}.items()])
    rows = controls(CASES)
    widths, samples, chunks = [], [], []
    for label in (FIXED,AGENT,*(name for _,name in CASES)):
        root, meta = process(label)
        first = next(r for r in [*read(B/"v58-controls.csv"),*rows] if r["label"]==label)
        if label in (FIXED,AGENT):
            for k in ("load_ms","prefill_ms","ttft_ms","last_ms"):
                first[k]=float(first[k])
        else:
            assert meta["sha256"]==SHA
        if ref := next((old for old,name in CASES if name==label), None):
            prior = process(ref)[0]
            for field in ("future_sweep ","sweep_space=","draft_shadow="):
                assert signatures(root,field)==signatures(prior,field)
        last = 0
        for line in signatures(root,"prefill pos="):
            end,seconds = (s.split("=")[1] for s in line.split()[1:])
            chunks.append(dict(label=label,start=last,end=end,cumulative_s=seconds))
            last = int(end)
        assert last==int(first["evaluated"])
        for line in signatures(root,"width_cost "):
            widths.append(dict(label=label, **dict(x.split("=") for x in line.split()[1:])))
        sweep, = signatures(root,"sweep_space=")
        traffic = dict(x.split("=") for x in sweep.split())
        samples.extend(dict(**sample, **traffic) for sample in hardware(label,first))
    write("trials",rows)
    write("chunks",chunks)
    write("rounds",widths)
    write("hardware",samples)


def check():
    data = read(B/"v58-trials.csv")
    refs = read(B/"v58-controls.csv")
    assert len(data)==20 and len({r["pid"] for r in data+refs})==6
    counts = defaultdict(list)
    for r in read(B/"v58-rounds.csv"):
        counts[r["label"],int(r["run"])].append(r)
    samples = read(B/"v58-hardware.csv")
    assert len(samples)==12
    stages = read(B/"v58-chunks.csv")
    for ref,name in [(None,FIXED),(None,AGENT),*CASES]:
        group = [r for r in data+refs if r["label"]==name]
        first = group[0]
        agent = first["case"]=="agent"
        assert len(group)==(4 if agent else 6)
        task = [r for r in stages if r["label"]==name]
        ends = [68864,132352,176128,192256,192384,192574] if agent else [68864,119552,149760,150000]
        assert [int(r["start"]) for r in task]==[0]+ends[:-1] and [int(r["end"]) for r in task]==ends
        times = [0]+[float(r["cumulative_s"]) for r in task]+[float(first["prefill_ms"])/1000]
        assert all(a<b for a,b in zip(times,times[1:]))
        assert not ref or first["map_tokenizer_ms"] and first["tokenize_ms"]
        telemetry = [r for r in samples if r["label"]==name]
        assert {r["phase"] for r in telemetry}=={"prefill","first_reply"}
        for item in telemetry:
            assert int(item["sweep_copies"])==(60 if agent else 36)
            assert int(item["sweep_bytes"])==(29192355840 if agent else 17515413504)
        if ref:
            for r,base in zip(group,[r for r in refs if r["label"]==ref],strict=True):
                assert r["binary_sha256"]==SHA
                assert int(r["shape_q8"])==int(name in ("v58-on","agent58-cache-on58"))
                for k in ("case","seed","cached","evaluated","visible","eos","rounds","proposals",
                          "accepted","rollbacks","expert_bytes","kv_bytes","output_ids_sha256"):
                    assert r[k]==base[k], (name,k)
        for i,r in enumerate(group):
            w = counts[name,i]
            assert int(r["free"])>=640*2**20 and int(r["seed"])==16+i
            assert {int(x["width"]) for x in w}<=set(WIDTHS) and len({x["width"] for x in w})==len(w)
            assert all(0<float(x["verify_ms"])<=float(x["total_ms"]) for x in w)
            if ref:
                for x,y in zip(w,counts[ref,i],strict=True):
                    assert all(x[k]==y[k] for k in ("width","rounds","accepted"))
            assert sum((int(x["width"])-1)*int(x["rounds"]) for x in w)==int(r["proposals"])
            for k in ("rounds","accepted"):
                assert sum(int(x[k]) for x in w)==int(r[k])
        intervals = [int(r["visible"])-1 for r in group]
        seconds = [(float(r["last_ms"])-float(r["ttft_ms"]))/1000 for r in group]
        rates = [n/s for n,s in zip(intervals,seconds,strict=True)]
        waits = [float(r["ttft_ms"]) for r in group[1:]]
        follow = sum(int(r["visible"]) for r in group[1:])*1000/sum(float(r["last_ms"]) for r in group[1:])
        print(name,"prefill TTFT wall (s)", *(round(v,3) for v in (float(first["prefill_ms"])/1000,
              float(first["ttft_ms"])/1000,float(first["process_s"]))),
              "pooled min median max",*(round(v,3) for v in (sum(intervals)/sum(seconds),min(rates),median(rates),max(rates))),
              "follow-up",round(follow,3),"TTFT median/max ms",round(median(waits),3),round(max(waits),3))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["export"]):
        raise SystemExit("enable assertions and pass export only for local raw data")
    if sys.argv[1:]:
        export()
    check()
