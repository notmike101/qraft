"""Read the host staging diagnostic, excluding process load and validation."""
import re
from pathlib import Path
from statistics import median
import sys

for label in sys.argv[1:]:
    log = Path(f'results/v8-stage-{label}.log').read_text(encoding='utf-8-sig')
    size = int(re.search(r'resident exact bytes=(\d+)', log)[1])
    assert size > 12 * 2**30
    print(label, 'resident bytes checked', size)
    matches = re.findall(r'^stage workers=(\d+) exact=149760 ms=([0-9.]+)', log, re.M)
    assert len(matches) == 36
    for n in [0, 1, 4, 8, 10, 20]:
        sample = [float(x) for k, x in matches if int(k) == n]
        assert len(sample) == 6
        print('workers',n,'median ms',round(median(sample),3),'range',min(sample),max(sample))
