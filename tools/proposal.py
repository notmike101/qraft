"""Build a manifest from the local BF16 file and run the offline diagnostic."""
import json,pathlib,struct,subprocess,hashlib
P=pathlib.Path
root=P('results/v2-taps')
model=P('C:/models/Qwen4-35B-A3B/DFlash2/model.safetensors')
with model.open('rb') as f, (root/'manifest.txt').open('w') as out:
    n,=struct.unpack('<Q',f.read(8))
    header=json.loads(f.read(n))
    for name,tensor in header.items():
        if name=='__metadata__': continue
        assert tensor['dtype']=='BF16'
        a,b=tensor['data_offsets']
        assert 0<=a<b<=model.stat().st_size-8-n and not (b-a)%2
        print(name,8+n+a,(b-a)//2,file=out)
with model.open('rb') as f: print('draft sha256',hashlib.file_digest(f,'sha256').hexdigest(),flush=True)
from bench import smi
print(smi(),flush=True)
if int(smi('--query-gpu=memory.free','--format=csv,noheader,nounits'))<23000:raise RuntimeError('GPU busy')
subprocess.run(['build/proposal.exe'],check=True)
