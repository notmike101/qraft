"""Reproduce and summarize the same-binary Dynamic 3.5 projection test."""
from pathlib import Path
import csv
import os
import statistics
import sys
from dynamic225 import read, ROOT, ARGS, idle, run
from storage226 import parse, save

ORDER = ("control-a","panel-a","panel-b","control-b")


def resources(name):
    def records(filename):
        with (ROOT/name/filename).open() as f:
            return list(csv.DictReader(f,skipinitialspace=True))
    host,gpu,wddm = (records(f+".csv") for f in ("host","gpu","wddm"))
    active = [r for r in gpu if int(r["utilization.gpu [%]"])>=90]
    return dict(name=name,peak_host_MiB=max(int(r["working_set"]) for r in host)/2**20,
                min_available_GiB=min(int(r["system_available"]) for r in host)/2**30,
                peak_device_MiB=max(int(r["dedicated"]) for r in wddm)/2**20,
                peak_shared_MiB=max(int(r["shared"]) for r in wddm)/2**20,
                max_temp_C=max(float(r["temperature.gpu"]) for r in gpu),
                active_clock_MHz=statistics.mean(float(r["clocks.current.sm [MHz]"]) for r in active),
                active_watts=statistics.mean(float(r["power.draw [W]"]) for r in active))


def collect(launch):
    reference = list(read("q225-fixed-a"))
    app,turns = [],[]
    for tag in ORDER:
        name = "q229-"+tag
        enabled = int(tag.startswith("panel"))
        if launch:
            os.environ.update(QRAFT_Q8_PANEL_HEAD=str(enabled),QRAFT_PLE_MODE="ram",
                              QWEN_EXE=str(Path("build/dynamic229/spec150.exe").resolve()))
            idle()
            run(name,ARGS)
        log = ROOT/name/"log.txt"
        assert f"panel_head_q8={enabled}" in log.read_text().splitlines()
        assert list(parse(log))[1]["ple_mode"]=="ram"
        rows = list(read(name))
        turns.extend(rows)
        for r,ref in zip(rows,reference,strict=True):
            for key in ("seed","eos","visible","ids_sha256","prompt_sha256","output_sha256",
                        "rounds","accepted","proposals","rollbacks","fallbacks"):
                assert ref[key]==r[key],(name,key)
        n = sum(int(r["visible"])-1 for r in rows)
        ms = sum(float(r["elapsed_ms"]) for r in rows)
        verify = sum(float(r["verify_ms"])*int(r["rounds"]) for r in rows)
        rounds = sum(int(r["rounds"]) for r in rows)
        row = rows[0]
        app.append(dict(name=name,enabled=enabled,exe_sha256=row["exe_sha256"],
                        wall_s=row["wall_s"],load_ms=row["load_ms"],prefill_ms=row["prefill_ms"],
                        first_ttft_ms=row["ttft_ms"],
                        warm_median_ttft_ms=statistics.median(float(r["ttft_ms"]) for r in rows[1:]),
                        visible_intervals=n,visible_ms=ms,pooled_tps=1000*n/ms,
                        min_tps=min(float(r["gen_tps"]) for r in rows),verify_ms=verify/rounds,
                        min_free_MiB=min(int(r["free"]) for r in rows)/2**20))
        print(name,app[-1]["pooled_tps"],app[-1]["min_tps"],app[-1]["verify_ms"],row["wall_s"])
    assert len({r["exe_sha256"] for r in app})==1
    save("benchmarks/v229-starts.csv",app)
    save("benchmarks/v229-turns.csv",turns)


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--launch"],["--review"]):
        raise SystemExit("python tools/panels229.py [--launch|--review]")
    if sys.argv[1:]==["--review"]:
        from review225 import export
        names = ["q229-review-panel","q229-review-control"]
        for i,name in enumerate(names):
            text = (ROOT/name/"log.txt").read_text()
            assert f"panel_head_q8={1-i}" in text and "ple_mode=ram" in text
        rows = list(export(["q225-cache-a",*names]))
        for i,r in enumerate(rows[4:]):
            for k in ("turn","input","cached","occupied","visible","eos","ids_sha256",
                      "output_sha256","passed","rounds","proposed","accepted"):
                assert r[k]==rows[i%4][k],(r["name"],k)
        assert len({r["sha256"] for r in rows[4:]})==1
        for i,name in enumerate(["q225-cache-a",*names]):
            lines = (ROOT/name/"log.txt").read_text().splitlines()
            phase = [s.split()[1:] for s in lines if s.startswith("per_round_ms ")]
            for row,ms in zip(rows[i*4:i*4+4],phase,strict=True):
                row.update(zip(("draft_ms","verify_ms","sample_ms","rollback_ms","commit_ms"),ms,strict=True))
        save("benchmarks/v229-review.csv",rows)
        save("benchmarks/v229-resources.csv",[resources(n) for n in ["q229-"+tag for tag in ORDER]+names])
    else:
        collect(bool(sys.argv[1:]))
