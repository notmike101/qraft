from pathlib import Path
import csv, json, hashlib, statistics, re
from html.parser import HTMLParser
R=Path('results')
cells=[R/'v4-slim-fresh',R/'v4-slim-repeat']
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
h=sha('build/qwen.exe')
assert h==json.loads(Path('profiles/v4-slim.hash').read_text(encoding="utf-8-sig"))['Hash'].lower()
assert len({json.loads((p/'identity.json').read_text())['pid'] for p in cells})==2
assert len({sha(p/'out.txt') for p in cells+[R/'v2-control']})==1
a=[]
for folder in cells:
    meta=json.loads((folder/'identity.json').read_text())
    assert meta['code']==0 and meta['sha256']==sha(meta['args'][0])==h and '--bench-load' not in meta['args']
    logs=(folder/'log.txt').read_text().splitlines()
    rows=list(csv.DictReader((folder/'timings.csv').open()))
    assert len(rows)==6 and len([v for v in logs if v=='compact_fallbacks=0'])==6
    timing=[list(map(float,v.split()[1:])) for v in logs if v.startswith('visible_ms ')]
    for row,vs in zip(rows,timing):
        assert int(row['prompt'])==150000 and int(row['visible'])==len(vs) and row['eos']=='1'
        a.append((len(vs)-1,vs[-1]-vs[0],int(row['cached']),float(row['ttft_ms']),float(row['p50']),float(row['p95']),float(row['e2e_tps'])))
    print(folder,'warm TTFT ms',statistics.median(v[3] for v in a[-5:]),'load',next(v for v in logs if v.startswith('load_ms=')))
assert len(a)==12 and sum(x[0]+1 for x in a)==4262
for title,s in [('cold',[v for v in a if not v[2]]),('warm',[v for v in a if v[2]]),('all',a)]:
    rates=[1000*v[0]/v[1] for v in s]
    print(title,'n',len(s),'min/median/pooled/max tok/s',min(rates), statistics.median(rates),1000*sum(v[0] for v in s)/sum(v[1] for v in s),max(rates),'median TTFT p50 p95 e2e',*[statistics.median(v[i] for v in s) for i in (3,4,5,6)])
    print('pass',sum(rate>=150 for rate in rates))
class Check(HTMLParser):
    plots=0
    def handle_starttag(self,tag,attrs):
        if tag=='a':assert (R/dict(attrs)['href']).exists()
        if tag=='polyline':
            assert len(dict(attrs)['points'].split())==a[self.plots][0]
            self.plots+=1
x=Check();x.feed((R/'150k.html').read_text(encoding='utf-8'));x.close()
assert x.plots==12
print("All charts, local report links, executable hashes, distinct process IDs and output bytes verified")
assert min(1000*v[0]/v[1] for v in a)>=150
