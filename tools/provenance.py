import csv, json, pathlib, hashlib, datetime
import numpy as np
D=pathlib.Path("results")
hashes=json.loads((D/'hashes.json').read_text())
remote=json.loads(pathlib.Path('refs/mtp-list.json').read_text())+json.loads(pathlib.Path('refs/q4-list.json').read_text())
for record in hashes:
    p=pathlib.Path(record['Path'])
    info=p.parent.parent/'.cache/huggingface/download'/p.parent.name/(p.name+'.metadata')
    rev,oid,ts=info.read_text().strip().splitlines()[:3]
    assert oid==record['Hash'].lower()
    print(p.name,rev,datetime.datetime.fromtimestamp(float(ts),datetime.timezone.utc).isoformat(),oid)
    print('upstream',next(x['lfs']['oid'] for x in remote if x['path'].endswith(p.name)))
weights=list(csv.DictReader(open(D/'weights.csv')))
emb={x['tensor']:x for x in weights if x['role']=='embedded'}
ext={x['tensor']:x for x in weights if x['role']=='external'}
print('shared',ext.keys()-emb.keys(),'missing',emb.keys()-ext.keys())
def read(x):
    with open(hashes[int(x['file'])]['Path'],'rb') as f:
        f.seek(int(x['absolute_offset']))
        return f.read(int(x['bytes']))
for name,x in sorted(emb.items()):
    y=ext[name]
    assert x['shape']==y['shape']
    if x['type']==y['type']:
        print(name,x['type'],'byte identical',read(x)==read(y))
print('unique external predictor bytes',sum(int(ext[k]['bytes']) for k in emb))
