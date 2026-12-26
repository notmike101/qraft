"""Attribute the measured visible intervals in an instrumented CUDA graph run."""
from pathlib import Path
from statistics import mean, median
import sys


def measured(label):
    lines = (Path("results") / label / "log.txt").read_text().splitlines()
    def rows(name):
        return [[float(v) for v in r.split()[1:]] for r in lines if r.startswith(name+" ")]
    visible, graph = rows("visible_ms"), rows("graph_ms")
    assert len(visible) == len(graph) == 6
    total, inside, outside = [], [], []
    print(label, "per seed mean ms per visible interval")
    for index, (emits, times) in enumerate(zip(visible, graph)):
        # The prompt head produces the first token. The last graph emits EOS.
        assert len(times) == len(emits) and min(times) > 0
        intervals = [b - a for a, b in zip(emits, emits[1:])]
        times = times[:-1]
        delays = [a - b for a, b in zip(intervals, times)]
        if index:
            total.extend(intervals)
            inside.extend(times)
            outside.extend(delays)
        print(index+16, "total %.5f graph %.5f remainder %.5f" %
              (mean(intervals), mean(times), mean(delays)))
    print("pooled warm", len(total), "intervals")
    print("mean %.5f graph %.5f other %.5f median other %.5f" %
          (mean(total), mean(inside), mean(outside), median(outside)))


for name in sys.argv[1:]:
    measured(name)
