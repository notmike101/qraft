"""Pair block timing arms in alternating order; reject missing trials or identities."""
import sys
import re
from pathlib import Path
from statistics import median
for tag in sys.argv[1:]:
    s=(Path('results')/(tag+'.log')).read_text(encoding='utf-8-sig')
    assert 'diagnostic_fixture=read tokens=150000' in s
    assert int(re.search('verify_free=(\\d+)',s)[1])>=640*2**20
    print(tag)
    for b in (2,4,8):
        vals=[(int(i),float(ms)) for i,ms in re.findall(fr'width={b} arm=(\d+) ms=([0-9.]+)',s)]
        assert [v[0] for v in vals]==[0,1,1,0,0,1,1,0]
        for i in (0,1):
            assert f'exact b={b} logits=3973120 arm={i}' in s
        pairs=[dict(vals[j:j+2]) for j in range(0,8,2)]
        delta=[p[1]-p[0] for p in pairs]
        print(b,'median ms',*[round(median(p[i] for p in pairs),4) for i in (0,1)],
              'paired delta',*[round(x,4) for x in delta],'median',round(median(delta),4))
