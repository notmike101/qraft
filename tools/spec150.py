"""Build the prompt-only cache sidecar, then exercise a live target and draft."""
from pathlib import Path
import hashlib
import struct
import sys
import os
import json
import re
import csv
from bench import run
if not __debug__:
    raise RuntimeError('Validation requires assertions enabled')

P=Path('results')
def prepare():
    src=P/'v4-mixed-taps'
    meta=json.loads((src/'identity.json').read_text())
    assert meta['code']==0 and '--mixed-taps' in meta['args'] and '--bench-load' not in meta['args']
    assert hashlib.sha256(Path(meta['args'][0]).read_bytes()).hexdigest()==meta['sha256']
    with (src/'log.txt').open() as f:
        prompt=next(line for line in f if line.startswith('prompt_ids '))
    ids=list(map(int,prompt.split()[1:]))
    assert len(ids)==150000
    with (src/'tap-0').open('rb') as f:
        tail=f.read(2048*10240*2)
    assert len(tail)==2048*10240*2
    payload=struct.pack('<150000i',*ids)+tail
    dest=P/'v6-input.bin'
    if dest.exists():
        assert dest.read_bytes()==payload
    else:
        with dest.open('xb') as out:
            out.write(payload)
    print('prompt and 2048 prefix-only feature rows',len(payload),hashlib.sha256(payload).hexdigest(),flush=True)

def check(name):
    folder=P/name
    meta=json.loads((folder/'identity.json').read_text())
    assert meta['code']==0 and hashlib.sha256(Path(meta['args'][0]).read_bytes()).hexdigest()==meta['sha256']
    log=(folder/'log.txt').read_text().splitlines()
    before=(P/'v2-control'/'log.txt').read_text().splitlines()
    def lines(key,src=log):return [x for x in src if x.startswith(key)]
    if '--fresh' in meta['args']:
        assert lines('prompt_ids ')==lines('prompt_ids ',before) and len(lines('prompt_ids '))==1
        assert lines('cached=')==['cached=0 evaluated=150000']+['cached=150000 evaluated=0']*(len(lines('run='))-1)
        ms=float(lines('prefill_ms=')[0].split('=')[1])
        print('fresh prefill seconds',ms/1000,'prompt tok/s',150000000/ms)
    if '--greedy' in meta['args']:
        greedy=P/'code150-fast'
        gold=(greedy/'log.txt').read_text().splitlines()
        assert lines('prompt_ids ',gold)==lines('prompt_ids ',before)
        ids=lines('generated_ids ',gold)[0]
        n=len(lines('run='))
        assert n>=1 and len(ids.split())==343 and lines('generated_ids ')==[ids]*n
        assert all(' visible=342 eos=1 ' in s for s in lines('run='))
        data=(greedy/'out.txt').read_bytes()
        count=len(lines('generated_ids ',gold))
        answer=data[:len(data)//count]
        assert answer*count==data and (folder/'out.txt').read_bytes()==answer*n
        print('greedy control matched 342 tokens, EOS and bytes for',n,'runs')
        return
    assert lines('generated_ids ')==lines('generated_ids ',before)
    assert (folder/'out.txt').read_bytes()==(P/'v2-control'/'out.txt').read_bytes()
    assert len(lines('run='))==6
    stats=[]
    for i,(s,v,p,bank,kv,ids) in enumerate(zip(lines('run='),lines('visible_ms '),lines('per_round_ms '),
                                              lines('bank_steps='),lines('kv_misses='),lines('generated_ids '),strict=True)):
        r=dict(re.findall(r'(\w+)=([0-9.]+)',s+' '+bank+' '+kv))
        assert int(r['seed'])==16+i and int(r['free'])>=640*2**20 and int(r['eos'])==1
        vs=list(map(float,v.split()[1:]))
        assert len(vs)==int(r['visible'])==len(ids.split())-1 and all(a<=b for a,b in zip(vs,vs[1:]))
        r['visible_ms']=vs[-1]-vs[0]
        assert abs(float(r['gen_tps'])-1000*(len(vs)-1)/r['visible_ms'])<.001
        r.update(zip(('draft_ms','verify_ms','sample_ms','rollback_ms','commit_ms'),map(float,p.split()[1:]),strict=True))
        stats.append(r)
    with (folder/'timings.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=stats[0].keys());w.writeheader();w.writerows(stats)
    print('exact 2131 visible IDs and rendered bytes; six EOS stops')
    for rows in (stats,stats[1:]):
        n=sum(int(r['visible'])-1 for r in rows)
        rounds=sum(int(r['rounds']) for r in rows)
        print(len(rows),'answers',n,'intervals',rounds,'rounds',n/rounds,'intervals per round',
              1000*n/sum(r['visible_ms'] for r in rows),'pooled visible tok/s')
        for metric in ('draft_ms','verify_ms','sample_ms','rollback_ms','commit_ms'):
            print(metric,round(sum(int(r['rounds'])*r[metric] for r in rows)/rounds,4))
        print('payload MB per visible interval',sum(int(r['link_bytes'])+int(r['kv_link_bytes']) for r in rows)/1e6/n)
if __name__=='__main__':
    if sys.argv[1]=='prepare':
        prepare()
    elif sys.argv[1]=='check':
        check(sys.argv[2])
    else:
        opts=sys.argv[2:]
        if '--fresh' in opts:
            prompt=json.loads((P/'code150-fast'/'identity.json').read_text())['args'][-1]
            opts.insert(opts.index('--fresh')+1,prompt)
        else:
            prepare()
        run(sys.argv[1],opts)
        check(sys.argv[1])