"""Compare graph-event medians with exact split contents for every arm."""
from pathlib import Path
import re
import statistics as st
import sys

def read(path):
    result = {}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        m=re.fullmatch(r'batch (\d+) (.+) exact=(\d+) median_us=([.0-9]+)',line)
        if not m:
            continue
        batch = int(m[1])
        assert int(m[3])==batch*16*33*258 and float(m[4])>0
        result.setdefault(batch,{}).setdefault(m[2],[]).append(float(m[4]))
    assert list(result)==[1,2,4,8,256]
    for values in result.values():
        assert len(values)>=14 and len(values['heads4 gatherfalse unroll8'])==2
    return result

files=[read(Path('results')/(name+'.txt')) for name in sys.argv[1:]]
for b in files[0]:
    def mean(k): return st.mean(st.mean(f[b][k]) for f in files)
    baseline='heads4 gatherfalse unroll8'
    print('width',b,'reference us',round(mean(baseline),3))
    for k in sorted(files[0][b], key=mean)[:4]:
        print(k,round(mean(k),3),'ratios',*[round(st.mean(f[b][k])/st.mean(f[b][baseline]),3) for f in files])
