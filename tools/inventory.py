"""Independent GGUF cross-check. Only this offline tool needs gguf and numpy."""
import gguf, glob, json, pathlib, collections, csv
root=pathlib.Path('C:/models/Qwen4-35B-A3B')
out=pathlib.Path('results')
roles=collections.Counter()
types=collections.Counter()
files=sorted(root.glob('UD-Q4_K_XL/*.gguf'))+list(root.glob('MTP/*.gguf'))
with open(out/'weights.csv','w',newline='') as f:
 w=csv.writer(f)
 w.writerow(['file','role','tensor','shape','type','absolute_offset','bytes'])
 for i,path in enumerate(files):
    r=gguf.GGUFReader(path)
    meta={k:v.contents() for k,v in r.fields.items() if not k.startswith('tokenizer.') or len(v.data)<5}
    (out/f'metadata{i}.json').write_text(json.dumps(meta,indent=2))
    if i==0:
        (out/'template.jinja').write_text(r.fields['tokenizer.chat_template'].contents(),encoding='utf8')
    if i<2:
        assert (meta['GGUF.version'],meta['split.no'],meta['split.count'],meta['split.tensors.count'])==(3,i,2,912)
    for t in r.tensors:
        n=t.name
        role=('external' if i==2 else 'ple_table' if i==1 else 'embedded' if n.startswith('blk.40.') else 'embedding' if n.startswith('token_embd') else 'head' if n=='output.weight' else 'experts' if '_exps.' in n else 'shared' if 'shexp' in n else 'hc' if 'hc_' in n else 'router' if 'gate_inp' in n else 'index' if 'indexer' in n else 'ple' if 'ple' in n else 'gdn' if int(n.split('.')[1])%4!=3 else 'qsa')
        typ=t.tensor_type.name
        roles[role]+=int(t.n_bytes)
        types[role,typ]+=1
        w.writerow([i,role,n,'x'.join(map(str,t.shape)),typ,t.data_offset,t.n_bytes])
        if n.startswith('blk.0.') and typ=='F32':print(n,t.data.mean(),t.data.min(),t.data.max())
print(roles,types)
(out/'roles.json').write_text(json.dumps(roles,indent=2))
