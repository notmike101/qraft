from pathlib import Path
import csv,statistics as st,json,math,re,hashlib,collections
D=Path('results')
def parse(line):
    return dict(re.findall(r'(\w+)=([^ ]+)',line))
def quant(v,p):
    if not v:return ''
    a=sorted(v)
    i=(len(a)-1)*p
    return round(a[int(i)]+(i-int(i))*(a[math.ceil(i)]-a[int(i)]),5)
def save(name,rows):
    if not rows:return
    with open(D/name,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
def peak(folder,device):
    with open(folder/'wddm.csv') as f:p=list(csv.DictReader(f))
    assert p,folder
    with open(folder/'gpu.csv') as f:
        gpu=[r for r in list(csv.reader(f))[1:] if len(r)==9]
    active=[r for r in gpu if int(r[2])>=80]
    def median(k):
        return st.median(float(v[k]) for v in active) if active else None
    return dict(wddm_samples=len(p),dedicated_peak=max(int(r['dedicated']) for r in p),
        shared_peak=max(int(r['shared']) for r in p),planned_pinned=int(device['pinned_weights']),
        active_samples=len(active),clock_mhz=median(5),mem_mhz=median(6),watts=median(4),
        peak_temp=max(float(r[3]) for r in gpu),pcie=str(sorted(set((r[7].strip(),r[8].strip()) for r in active))))
records=[];memory=[];branches=[];pairs=[];aggregates=[]
for file in sorted(D.glob('*/identity.json')):
    folder=file.parent
    name=folder.name
    meta=json.loads(file.read_text())
    if meta.get('code')!=0:continue
    logs=(folder/'log.txt').read_text(errors='replace').splitlines()
    dev=next((parse(x) for x in logs if x.startswith('device_weights')),None)
    if not dev:continue
    load=next((parse(x) for x in logs if x.startswith(('load_ms=','weight_load_ms='))),{})
    status=peak(folder,dev)
    status['pinned_kv']=next((int(parse(x)['pinned']) for x in logs if x.startswith('prompt_kv ')),0)
    status['planned_pinned']+=status['pinned_kv']
    reserve=next((int(parse(x)['reserve']) for x in logs if ' reserve=' in x),0)
    planned=reserve+int(dev['device_weights'])
    memory.append(dict(name=name,**dev,**status,planned_device=planned,
        overhead_vs_plan=status['dedicated_peak']-planned,shared_beyond_pins=status['shared_peak']-status['planned_pinned'],
        load_ms=load.get('load_ms',''),post_load_free=load.get('free',''),arena_used=load.get('arena','')))
    ctx={'name':name}
    cached=0
    for line in logs:
        if line.startswith('pair='):ctx.update(parse(line))
        elif line.startswith('cached='):cached=int(parse(line)['cached'])
        elif line.startswith('checkpoint='):branches.append(dict(name=name,**parse(line)))
        elif line.startswith('mtp rounds='):ctx.update(parse(line))
        elif line.startswith('generated_ids'):
            ids=line.split()[1:]
            ctx['id_hash']=hashlib.sha256(' '.join(ids).encode()).hexdigest()[:16]
        elif line.startswith('visible_ms'):
            times=list(map(float,line.split()[1:]))
            intervals=[y-x for x,y in zip(times,times[1:])]
            ctx['p50_ms']=quant(intervals,.5);ctx['p95_ms']=quant(intervals,.95)
            if 'stream' in ctx:records.append(ctx);ctx={'name':name}
        elif line.startswith('stream='):ctx.update(parse(line))
        elif line.startswith('aggregate='):aggregates.append(dict(name=name,**parse(line)))
        elif line.startswith('run='):
            ctx.update(parse(line))
            assert len(times)==int(ctx['visible'])==len(ids),name
            ctx['cached']=cached
            ctx['committed_tps']=round((len(ids)+int(ctx['eos']))*1000/float(ctx['wall_ms']),4)
            ctx['finish']='eos' if int(ctx['eos']) else 'cap'
            records.append(ctx);ctx={'name':name}
    group=[r for r in records if r['name']==name and 'arm' in r and r['warmup']=='0']
    if group:
        for i in range(0,len(group),2):
            a,b=sorted(group[i:i+2],key=lambda x:x['arm'])
            assert a['seed']==b['seed']
            pairs.append(dict(name=name,pair=i//2,order=group[i]['arm']+group[i+1]['arm'],same=a['id_hash']==b['id_hash'],
                **{k:round(float(b[k])-float(a[k]),4) for k in ['prompt_tps','ttft_ms','gen_tps','e2e_tps']}))
save('requests.csv',records);save('monitors.csv',memory);save('pairs.csv',pairs);save('checkpoints.csv',branches);save('batches.csv',aggregates)
summary=[]
for source,fields in [(records,('name','arm','prompt','cached','stream')),(aggregates,('name','aggregate'))]:
    groups=collections.defaultdict(list)
    for r in source:
        if r.get('warmup')!='1':groups[tuple(r.get(k,'') for k in fields)].append(r)
    for key,rows in groups.items():
        row=dict(zip(fields,key));row.update(n=len(rows))
        for metric in ('prompt_tps','ttft_ms','visible','gen_tps','e2e_tps','p50_ms','p95_ms','wall_ms'):
            vals=[float(r[metric]) for r in rows if r.get(metric,'')!='']
            if vals:
                row[metric]=round(st.median(vals),4)
                row[metric+'_range']=f'{min(vals):.3f}..{max(vals):.3f}'
        summary.append(row)
save('summary.csv',summary)
print(len(records),'requests',len(memory),'monitored processes',len(pairs),'pairs')