"""Compare the time needed per seed with measured expert traffic.

Offline sensitivity analysis. No inference, hardware counters or future routing
data are used here. A process-wide service rate is not a latency guarantee.
"""
import csv
from pathlib import Path
from statistics import mean, median


def read(name):
    with (Path("benchmarks") / name).open() as f:
        return list(csv.DictReader(f))


def service():
    # Added bytes per added microsecond over the four-to-eight miss interval.
    # Width and weight format are matched. The graph already includes lookups,
    # both streams and the same number of output positions at each endpoint.
    measurements = {(r["trial"], int(r["type"]), int(r["width"]), int(r["misses"])): float(r["median_us"])
                    for r in read("v44-gate.csv") if r["mode"] == "2"}
    rates = []
    for trial in "ab":
        for kind, size in [(12, 2*589824+720896), (13, 2*720896+860160)]:
            for width in (2, 3, 4, 6, 8):
                times = [measurements[trial, kind, width, k] for k in (4, 8)]
                assert times[1] > times[0] > 0
                rates.append(4*size / (1000*(times[1]-times[0])))
    print("four to eight misses, incremental GB/s, min median max", *(round(x, 4) for x in
          (min(rates), median(rates), max(rates))))
    return median(rates)


def report():
    rate = service()
    samples = [r for r in read("coding150k.csv") if r["build"] == "v44"]
    assert len(samples) == 12
    requests = [r for r in read("v43-recent.csv") if r["workload"] == "fixed" and r["window"] == "0"]
    assert len(requests) == 6 and [int(r["part"]) for r in requests] == list(range(6))
    delta = 0.
    weighted_ms = 0.
    total = 0
    compulsory = 0
    print("seed mean_ms worst_ms gap_to_300_ms_mean gap_to_300_ms_worst expert_MB first_access_MB "
          "all_service_ms repeat_service_ms")
    for seed, req in enumerate(requests, 16):
        pair = [r for r in samples if int(r["seed"]) == seed]
        assert {r["start"] for r in pair} == {"A", "B"}
        assert all(pair[0][k] == pair[1][k] for k in ("visible", "rounds", "link_bytes", "output_ids_sha256"))
        byte_count = int(req["request_bytes"])
        first = int(req["first_access_bytes"])
        assert 0 <= first <= byte_count == int(pair[0]["link_bytes"])
        intervals = int(pair[0]["visible"]) - 1
        times = [float(r["stream_ms"]) for r in pair]
        gap = max(0., mean(times)-1000*intervals/300)
        worst = max(0., max(times)-1000*intervals/300)
        print(seed, *(round(x, 3) for x in (mean(times), max(times), gap, worst, byte_count/1e6,
              first/1e6, byte_count/1e6/rate, (byte_count-first)/1e6/rate)))
        delta += gap
        weighted_ms += mean(times)-1000*intervals/305.351
        total += byte_count
        compulsory += first
    print("ms to save per six replies for the pooled rate", round(weighted_ms, 3))
    print("sum of positive gaps for the per-seed means at 300", round(delta, 3))
    print("all expert bytes at measured rate, ms", round(total/1e6/rate, 3))
    print("bytes after initial demand at measured rate, ms", round((total-compulsory)/1e6/rate, 3))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    report()
