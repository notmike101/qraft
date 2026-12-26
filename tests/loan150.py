"""Check the actual 150K staging plan and compare explicit traffic with the previous engine."""
from pathlib import Path
import json
import re
import sys

if not __debug__:
    raise RuntimeError("Run with assertions enabled")


def read(name):
    root = Path("results") / name
    meta = json.loads((root / "identity.json").read_text())
    assert "--fresh" in meta["args"] and "--profile" not in meta["args"]
    log = (root / "log.txt").read_text()
    layers = int(re.search(r"host_layers=(\d+)", log)[1])
    space, copies, payload = map(int, re.search(
        r"sweep_space=(\d+) sweep_copies=(\d+) sweep_bytes=(\d+)", log).groups())
    positions = list(map(int, re.findall(r"^prefill pos=(\d+)", log, re.M)))
    assert positions[-2:] == [149760, 150000]
    assert copies == (layers + 2) * (len(positions) - 1)
    shadow = 0
    plane = 256 * 8192 * 4
    inputs = 256 * (4 + 1152 * 2)
    capacity = space // (plane + inputs)
    if "--loan" in meta["args"]:
        shadow, journal, capacity, feature = map(int, re.search(
            r"draft_shadow=(\d+) journal_scratch=(\d+) sweep_chunks=(\d+) feature_offset=(\d+)", log).groups())
        assert 0 < shadow <= feature
        assert capacity == min(space // plane + shadow // plane, journal // inputs)
        assert capacity * inputs <= journal
        assert max(0, capacity - space // plane) * plane <= shadow
    step = capacity * 256
    assert positions[:-1] == list(range(step, 149760, step)) + [149760]
    print(name, "sweeps", len(positions)-1, "bank copies", copies, "H2D bank bytes", payload,
          "D2H and H2D shadow bytes each", shadow, "accounted total", payload + 2*shadow)
    return payload + 2 * shadow


if __name__ == "__main__":
    baseline = read(sys.argv[1])
    for name in sys.argv[2:]:
        total = read(name)
        print("reduction GB", (baseline-total)/1e9, "percent", 100*(1-total/baseline))
    print("Only scheduled bank copies and the draft round trip are counted.")
