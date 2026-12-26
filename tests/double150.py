"""Throughput and identity gate. Quality, profilers and memory need separate review."""
import csv
import json
import sys
import statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from compare150 import summary, read

BASE = 152.67543035611448
MIN_POOLED = max(BASE*2,305.351)
ROOT = Path('results')

def evaluate(names):
    assert __debug__, 'assertions required'
    if len(names)!=2 or names[0]==names[1]:
        raise ValueError('two independent fresh runs required')
    processes=set()
    binaries=set()
    stats=[]
    for name in names:
        m=summary(ROOT,name)
        folder=ROOT/name
        meta=json.loads((folder/'identity.json').read_text())
        assert '--profile' not in meta['args']
        binaries.add(meta['sha256'])
        processes.add(meta['pid'])
        print(m)
        with (folder/'timings.csv').open() as f:
            rows=list(csv.DictReader(f))
        for row,line in zip(rows,read(folder,'visible_ms'),strict=True):
            ms=list(map(float,line.split()[1:]))
            assert len(ms)==int(row['visible']) and int(row['prompt'])==150000
            assert all(a<b for a,b in zip(ms,ms[1:]))
            stats.append((len(ms)-1,ms[-1]-ms[0],int(row['cached'])))
    assert len(binaries)==1 and len(processes)==2 and len(stats)==12
    assert sum(x[0] for x in stats)==4250
    for label,sub in [('fresh',[x for x in stats if not x[2]]),
                      ('warm',[x for x in stats if x[2]]),('overall',stats)]:
        speeds=[1000*n/t for n,t,_ in sub]
        pooled=1000*sum(x[0] for x in sub)/sum(x[1] for x in sub)
        print(label,'min median pooled max',min(speeds),statistics.median(speeds),pooled,max(speeds))
    print('pooled gain %',100*(pooled/BASE-1),'at least 300 tok/s',sum(v>=300 for v in speeds),'of 12')
    return 0 if min(speeds)>=300 and pooled>=MIN_POOLED else 2

if __name__=='__main__':
    sys.exit(evaluate(sys.argv[1:]))
