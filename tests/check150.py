"""Compare like-for-like requests, keeping cold and hit measurements separate."""
import hashlib,json,pathlib,statistics as st,sys,re,csv
P=pathlib.Path
def get(name):
    d=P('results')/name
    identity=json.loads((d/'identity.json').read_text())
    assert identity['code']==0,name
    lines=(d/'log.txt').read_text().splitlines()
    def fields(s):
        return [x for x in lines if x.startswith(s)]
    prompt=fields('prompt_ids')[0]
    outputs=fields('generated_ids')
    vtimes=fields('visible_ms')
    stats=fields('run=')
    cache=fields('cached=')
    bank=fields('bank_steps=')
    kv=fields('kv_misses=')
    if '--kv-prior' in identity['args']:
        assert len(kv)==len(bank)==len(stats)
    assert len(outputs)==len(stats)==len(vtimes)==len(cache)
    rows=[]
    for i,stat in enumerate(stats):
        r=dict(re.findall(r'(\w+)=([\d.]+)',stat+' '+cache[i]+(' '+bank[i] if bank else '')))
        ids=outputs[i].split()[1:]
        ms=list(map(float,vtimes[i].split()[1:]))
        assert len(ids)==len(ms)==int(r['visible'])
        assert len(prompt.split())-1==int(r['prompt'])
        gaps=[v-u for u,v in zip(ms,ms[1:])]
        if gaps:
            r.update(p50=st.median(gaps),p95=st.quantiles(gaps,n=20,method='inclusive')[18])
            assert abs(float(r['gen_tps'])-1000/st.mean(gaps))<.01
        r.update(id_hash=hashlib.sha256(outputs[i].encode()).hexdigest()[:16])
        if bank:r.update(MB_per_token=round(int(r['link_bytes'])/max(1,int(r['bank_steps']))/1e6,3))
        if kv:
            r.update(dict(re.findall(r'(\w+)=(\d+)',kv[i])))
            assert int(r['kv_misses'])*8192==int(r['kv_link_bytes'])
            r.update(combined_MB_per_token=round((int(r['link_bytes'])+int(r['kv_link_bytes']))/max(1,int(r['bank_steps']))/1e6,3))
        rows.append(r)
    with (d/'timings.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader();writer.writerows(rows)
    first=rows[0]
    print(name,'load',fields('load_ms=')[0],'first evaluated',first['evaluated'],'prompt_tps',first['prompt_tps'],'ttft_ms',first['ttft_ms'],'gen_tps',first['gen_tps'])
    for r in rows:
        print(r['seed'],r['id_hash'],r['visible'],'eos='+r['eos'],r['gen_tps'],r.get('MB_per_token',''))
    if len(rows)>1:
        for k in ('gen_tps','ttft_ms','e2e_tps','p50','p95','MB_per_token','combined_MB_per_token'):
            if k in first:
                vals=[float(r[k]) for r in rows[1:]]
                print('post-warmup',k,'n',len(vals),'median/min/max',*(round(f(vals),4) for f in (st.median,min,max)))
    return prompt,outputs,rows
if __name__=='__main__':
    a=sys.argv[1]
    prompt,ids,rows=get(a)
    for b in sys.argv[2:]:
        p,out,s=get(b)
        assert p==prompt,'prompt IDs'
        for r,t,x,y in zip(rows,s,ids,out):
            assert r['seed']==t['seed'] and x==y and r['eos']==t['eos'],(a,b,t['seed'])
        assert len(out)==len(ids)
        assert (P('results')/a/'out.txt').read_bytes()==(P('results')/b/'out.txt').read_bytes()
        heads=[P('results')/k/'head.f32' for k in (a,b)]
        if all(f.exists() for f in heads):
            assert heads[0].stat().st_size==248320*4 and heads[0].read_bytes()==heads[1].read_bytes()
            print('all 248320 logits bit exact')
        print('matched prompt, emitted text, EOS and output IDs across',len(rows),'runs')