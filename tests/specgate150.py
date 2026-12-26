"""Independent two-process gate for spec150's fixed model and sampling contract."""
import csv
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from spec150 import check
from double150 import MIN_POOLED, BASE

def evaluate(names):
    if len(names)!=2 or len(set(names))!=2:
        raise ValueError('two different run labels required')
    identities, processes, rows=set(),set(),[]
    for name in names:
        d=Path('results')/name
        meta=json.loads((d/'identity.json').read_text())
        assert meta['args'].count('--fresh')==1 and '--profile' not in meta['args']
        identities.add((meta['sha256'],tuple(meta['args'][1:])))
        processes.add(meta['pid'])
        check(name)
        with (d/'timings.csv').open() as f:
            part=list(csv.DictReader(f))
        assert len(part)==6
        rows.extend(part)
        with (d/'wddm.csv').open() as f:
            wddm=list(csv.DictReader(f))
        with (d/'gpu.csv').open() as f:
            gpu=list(csv.reader(f))[1:]
        assert len(gpu)>50 and len(wddm)>50 and all(len(x)==9 for x in gpu)
        print(name,'headroom MiB at stream ends',min(int(x['free']) for x in part)/2**20,
              'peak dedicated/shared MiB',*[max(int(x[k]) for x in wddm)/2**20 for k in ('dedicated','shared')],
              'max C',max(float(x[3]) for x in gpu),
              'PCIe gen/width under load',sorted(set((int(x[7]),int(x[8])) for x in gpu if int(x[2])>80)))
        print('first TTFT s',float(part[0]['ttft_ms'])/1000,
              'median hit TTFT ms',st.median(float(x['ttft_ms']) for x in part[1:]))
    assert len(identities)==1 and len(processes)==2
    assert sum(int(x['visible'])-1 for x in rows)==4250
    for tag,sub in [('fresh',rows[::6]),('warm',[x for x in rows if x['run']!='0']),('all',rows)]:
        speeds=[float(x['gen_tps']) for x in sub]
        n=sum(int(x['visible'])-1 for x in sub)
        ms=sum(float(x['visible_ms']) for x in sub)
        pooled=1000*n/ms
        print(tag,'min median pooled max',min(speeds),st.median(speeds),pooled,max(speeds),
              'request rate',1000*(n+len(sub))/(ms+sum(float(x['ttft_ms']) for x in sub)),
              'payload MB/interval',sum(int(x['link_bytes'])+int(x['kv_link_bytes']) for x in sub)/1e6/n)
    print('gain %',100*(pooled/BASE-1),'streams >=300',sum(x>=300 for x in speeds),'of 12')
    return 0 if min(speeds)>=300 and pooled>=MIN_POOLED else 2

if __name__=='__main__':
    sys.exit(evaluate(sys.argv[1:]))
