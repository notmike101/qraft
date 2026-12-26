"""Estimate expert traffic with a fixed calibration histogram, independent of test outputs."""
from pathlib import Path
import numpy as np
from shared150 import shared, hist
import sys

data = np.fromfile(Path(sys.argv[1]), dtype=np.int32)
magic, version, length = data[:3]
counts = data[3:].reshape(40, 256)
assert magic == 0x52545134 and version == 1 and length > 0
assert counts.min() >= 0 and counts.max() <= length and (counts.sum(axis=1) == length * 8).all()
prompt = hist / 1200000
code = counts / (8 * length)
for name, signal in (("prompt", prompt), ("equal blend", prompt + code), ("code only", code)):
    print(name, "tokens", length, "MB/step", shared(215, .999, 16, signal), flush=True)

for n in (16, 256, 1024):
    print("code heat",n,"MB/step",shared(215,.999,n,code,code), flush=True)

print("shared initial rank",shared(215,.999,16,code,code,True),flush=True)
