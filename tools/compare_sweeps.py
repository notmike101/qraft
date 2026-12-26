"""Compare the padded pool runs. Earlier transfer counts are reconstructed."""
import re
from pathlib import Path
from statistics import mean

root=Path('results')
stats = {'prompt': [], 'wide': []}
for letter in 'ab':
    logs = {}
    for tag in stats:
        name = f'v4-v8-{tag}-{letter}'
        logs[tag] = log = (root/name/'log.txt').read_text()
        assert 'cached=0 evaluated=150000' in log
        assert log.count('cached=150000 evaluated=0')==5
        assert re.search(r'host_layers=(\d+)',log)[1]=='11'
        assert re.search(r'bank_padding=(\d+)',log)[1]=='260046848'
        pos = [int(x) for x in re.findall(r'prefill pos=(\d+)',log)]
        assert pos[-2:]==[149760,150000] and all(0<x<y for x,y in zip(pos,pos[1:]))
        load,pre,first = [float(re.search(k+r'=([0-9.]+)',log)[1])/1000
                          for k in ('load_ms','prefill_ms','ttft_ms')]
        stats[tag].append((load,pre,first,load+first,len(pos)-1))
        print(name,'load, prefill, TTFT, load plus TTFT s, sweeps',*stats[tag][-1])
    for key in ['prompt_ids ', 'generated_ids ', 'widths ']:
        assert [x for x in logs['prompt'].splitlines() if x.startswith(key)] == [
            x for x in logs['wide'].splitlines() if x.startswith(key)]
    copies,size = map(int,re.search(r'sweep_copies=(\d+) sweep_bytes=(\d+)',logs['wide']).groups())
    n, m = stats['prompt'][-1][-1],stats['wide'][-1][-1]
    assert copies == m*13 and size%m==0 and (n,m)==(25,12)
    print("wide scheduled bank uploads",copies,size,"bytes. Prior inferred",n*13,size//m*n,
          "bytes. Reduction %",round(100*(1-m/n),2))
for tag,rows in stats.items():
    print(tag,'mean load, prefill, TTFT, load plus TTFT s',*[round(mean(x),5) for x in list(zip(*rows))[:4]])
