"""Compare padded and split expert tiles on 256 prompt positions."""
import collections
import re
import statistics
import sys
from pathlib import Path

cells=collections.defaultdict(lambda:collections.defaultdict(list))
for line in Path(sys.argv[1]).read_text(encoding='utf-8-sig').splitlines():
    mode=line.split(' ',1)[0]
    if mode not in ('tiny','tails','scatter','split','split8'):
        continue
    row=dict(re.findall(r'(\w+)=([.\w]+)',line))
    assert row['inputs']=='8' and row['outputs']==('8' if mode=='split8' else '4') and row['batch']=='256'
    assert int(row['exact'])==256*8*(2048 if row['role']=='down' else 512)
    cells[(int(row['layer']),row['role'])][mode].append(float(row['us']))
assert len(cells)==4
for (layer,role),cell in cells.items():
    assert [len(cell[k]) for k in ('scatter','tails','tiny')]==[5,3,3]
    a,b,c=[statistics.median(cell[k]) for k in ('scatter','tails','tiny')]
    print(f"{layer} {role}: scatter {a:.2f} us, tails {b:.2f} us ({100*(1-b/a):+.2f}%), "
          f"tiny {c:.2f} us ({100*(1-c/a):+.2f}%)")
    for k in ('split','split8'):
        if k in cell:
            assert len(cell[k])==3
            t=statistics.median(cell[k])
            print(f"  {k} {t:.2f} us ({100*(1-t/a):+.2f}%)")