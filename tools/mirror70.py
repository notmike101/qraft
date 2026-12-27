"""Secondary evaluation only. Reproduce the pinned wheels incident from its frozen opening."""
from datetime import datetime
from pathlib import Path
import sys

from incident64 import Incident, check, export, measure
from opening58 import B, process, read, signatures
from trials58 import hardware
from basalt70 import BINARY, save
from wheels_case import TASKS, feedback

RUNS = ["agent68-wheels-control70","agent69-wheels-group70","agent70-wheels-pairs70",
        "agent70-wheels-pairs70b","agent69-wheels-group70b","agent68-wheels-control70b"]
CASE = Incident(70,BINARY,RUNS,("agent68-cache-base69","agent69-cache-four69"),("four_chunks","q8_pairs"),
                Path("results/agent68-wheels-count69-inputs"),("pip/",),79,195806,6,feedback,save)


def details():
    # Opening timestamps exclude setup in the native request timer. The
    # initial tool request can finish between two 500 ms samples, so only
    # compare the sustained prefill window for device statistics.
    origin = None
    for label in RUNS:
        root,meta = process(label)
        first = next(measure(label,CASE))
        first["prefill_ms"] = first["prefill_s"]*1000
        data = next(hardware(label,first))
        assert data["phase"]=="prefill"
        start = datetime.fromisoformat(meta["started"])
        if origin is None:
            origin = start
        sweep, = signatures(root,"sweep_space=")
        traffic = dict(kv.split("=") for kv in sweep.split())
        groups = signatures(root,"four_windows=")
        assert bool(groups)==bool(CASE.flags(label)["four_chunks"])
        windows = int(groups[0].split("=")[1]) if groups else 0
        permanent = 91 if windows else 94
        launches = signatures(root,"future_sweep ")
        expected = []
        pos = 0
        # Last incomplete group uses the original path. Seven device KV layers
        # have space past the frontier until the outstanding expert reads end.
        while pos<764:
            size = max(k for k in range(1,min(269,764-pos)+1) if
                       k<=permanent or pos+k-permanent+16*((k-permanent+6)//7)<=204032//256)
            borrowed = max(0,size-permanent)
            expected.append(f"future_sweep pos={pos*256} chunks={size} borrowed={borrowed} "
                            f"first_cache=3 permanent={permanent}")
            pos += size
        assert launches==expected
        assert signatures(root,"min_free_vram_mib=")==["min_free_vram_mib=640 min_free_ram_mib=16384"]
        assert signatures(root,"host_workers=")[0].startswith("host_workers=8 host_load=1 ")
        yield dict(**data,pid=meta["pid"],start_s=(start-origin).total_seconds(),exit_code=meta["code"],
                   four_windows=windows,**traffic)


def tables():
    for key,pattern in (("rounds","width_cost "),("chunks","prefill pos=")):
        rows = []
        for label in RUNS:
            root,_ = process(label)
            for line in signatures(root,pattern):
                fields = dict(kv.split("=") for kv in line.split()[1:])
                rows.append(dict(label=label,**fields))
        save("incident-"+key,rows)
    save("incident-hardware",list(details()))


def check_details():
    last = -1
    turns = read(B/"v70-incident.csv")
    costs = read(B/"v70-incident-rounds.csv")
    stages = read(B/"v70-incident-chunks.csv")
    for label,h in zip(RUNS,read(B/"v70-incident-hardware.csv"),strict=True):
        group = [r for r in turns if r["label"]==label]
        assert h["label"]==label and h["pid"]==group[0]["pid"]
        assert float(h["start_s"])>last and int(h["exit_code"])==0
        last = float(h["start_s"])+float(group[0]["process_s"])
        assert int(h["min_available"])>=16*2**30 and float(h["gpu_pct"])<=100
        four = CASE.flags(label)["four_chunks"]
        assert int(h["sweep_space"])==(186 if four else 210)*2**20
        chunks = [r for r in stages if r["label"]==label]
        positions = [int(r["pos"]) for r in chunks]
        expected = [68864,133120,177920] if four else [68864,133888,178944]
        assert positions==expected+[195584,CASE.tokens]
        assert (int(h["sweep_copies"]),int(h["sweep_bytes"]))==(60,29192355840)
        assert all(0<float(r["time"])<=float(group[0]["prefill_s"])+.001 for r in chunks)
        assert int(h["four_windows"])==(7182 if four else 0)
        for i,t in enumerate(group):
            data = [r for r in costs if r["label"]==label and int(r["run"])==i]
            assert len({r["width"] for r in data})==len(data)
            assert sum(int(r["accepted"]) for r in data)==int(t["accepted"])
            assert sum(int(r["rounds"]) for r in data)==int(t["rounds"])
            for r in data:
                assert r["rounds"]==t["w"+r["width"]]
                assert 0<float(r["verify_ms"])<=float(r["total_ms"])


def verify():
    check(CASE)
    check_details()
    source = read(B/"v70-incident-files.csv")
    assert sum(int(row["bytes"]) for row in source)==823186
    assert sorted({int(row["group"]) for row in source})==list(range(7))
    for i,row in enumerate(read(B/"v70-incident.csv")):
        assert row["task"]==TASKS[i%CASE.turns]
        assert row["passed"] in ("True","False")
        assert float(row["min_host_free_gib"])>=16
        assert row["eos"]=="True" or int(row["visible"])==768


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        export(CASE)
        tables()
    elif len(sys.argv)==2:
        for row in measure(sys.argv[1],CASE):
            print(row["task"],row["passed"],row["visible"],row["ttft_ms"],row["visible_tps"])
        sys.exit()
    else:
        assert len(sys.argv)==1
    verify()
