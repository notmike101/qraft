from pathlib import Path
import numpy as np
root=Path('results')
oracle=np.load(root/'oracle.npz')
mismatch=[]
for name,a in oracle.items():
    if name=='ids':continue
    integer=name.startswith('r')
    b=np.fromfile(root/'trace'/name,dtype='i' if integer else 'f')
    if name=='embedding':b=b.reshape(-1,4,2048)[:,0,:]
    b=b.reshape(a.shape)
    a,b=a.astype('d'),b.astype('d')
    diff=np.abs(a-b)
    cos=np.sum(a*b,dtype='d')/np.sqrt(np.sum(a*a,dtype='d')*np.sum(b*b,dtype='d'))
    if integer:ok=np.array_equal(a,b)
    elif name in ('ple','embedding'):ok=diff.max()<=1e-6
    elif name=='logits':ok=cos>=.999 and a.argmax()==b.argmax()
    else:ok=np.allclose(a,b,rtol=2e-4,atol=2e-4)
    if not ok:mismatch.append(name)
    print(name,'max',diff.max(),'rms',np.sqrt(np.mean(diff**2)),'cos',cos,'changed',np.count_nonzero(diff),'ok',ok)
    if name=='logits':print('top1',a.argmax(),b.argmax())
print('mismatches',mismatch)
if mismatch:raise SystemExit(1)
