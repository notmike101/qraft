"""Offline CPU oracle. Reads the independent gguf-py inventory and original bytes.
No engine runtime or generated parameters are used for the forward calculation.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='4'
import numpy as np, csv, json, pathlib, gguf, sys, time
from functools import partial
D=pathlib.Path('results')
data=[np.memmap(m['Path'],mode='r',dtype=np.uint8) for m in json.loads((D/'hashes.json').read_text())[:2]]
ts={r['tensor']:r for r in csv.DictReader(open(D/'weights.csv')) if r['file']!='2'}
meta=json.loads((D/'metadata0.json').read_text())
def tensor(name,idx=None):
    r=ts[name]
    shape=list(map(int,r['shape'].split('x')))[::-1]
    typ=gguf.GGMLQuantizationType[r['type']]
    off,n=int(r['absolute_offset']),int(r['bytes'])
    if len(shape)>1 and idx is not None:
        n//=shape.pop(0)
        off+=n*int(idx)
    a=data[int(r['file'])][off:off+n]
    if typ.name=='F32':x=a.view('<f4')
    elif typ.name=='F16':x=a.view('<f2')
    elif typ.name=='BF16':x=(a.view('<u2').astype('<u4')<<16).view('<f4')
    else:x=gguf.dequantize(a.reshape(-1,gguf.GGML_QUANT_SIZES[typ][1]),typ)
    return x.reshape(shape).astype(np.float64)
def norm(x,w):
    return x*w/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-6)
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-700,700)))
def silu(x):return x*sigmoid(x)
def softmax(x):
    z=np.exp(x-x.max(-1,keepdims=True))
    return z/z.sum(-1,keepdims=True)
def hc(res,name,final=False):
    z=norm(res,tensor(name+'norm.weight').reshape(4,2048)).reshape(len(res),-1)
    p=z@tensor(name+('down.weight' if final else 'down_inject.weight')).T/4
    g=sigmoid(silu(p[:,:256])@tensor(name+'up.weight').T)
    return (z*g).reshape(res.shape).mean(1),2*sigmoid(p[:,256:,None])
def conv(x,w,stride=1):
    pad=np.pad(x,((3*stride,0),(0,0)))
    return silu(sum(pad[i*stride:i*stride+len(x)]*w[:,i] for i in range(4)))
def rows(ids):
    m,o,s=[meta['qwen4exp.ple.'+k] for k in ('layer_multipliers','head_offsets','head_vocab_sizes')]
    prev=[248044,248044]
    result=[]
    for tok in ids:
        h=tok*m[0]^prev[-1]*m[1]
        result.append([o[j]+(h if j<8 else h^(prev[-2]*m[2]))%s[j] for j in range(16)])
        prev=[248044,248044] if tok==248044 else [prev[-1],tok]
    return result
def rotary(x):
    angle=np.arange(len(x))[:,None,None]*1e7**(-np.arange(32)/32.)
    a=x[:,:,:32].copy();b=x[:,:,32:64].copy()
    x[:,:,:32]=a*np.cos(angle)-b*np.sin(angle)
    x[:,:,32:64]=a*np.sin(angle)+b*np.cos(angle)
    return x
def main(ids):
    count=len(ids)
    res=np.repeat(np.stack([tensor('token_embd.weight',i) for i in ids])[:,None,:],4,axis=1)
    check={'ids':np.array(ids),'rows':np.array(rows(ids)),'embedding':res[:,0,:].copy()}
    start=time.monotonic()
    for l in range(40):
        name=f'blk.{l}.'
        def w(key):return tensor(name+key+'.weight')
        if l==1:
            e=np.stack([np.concatenate([tensor('per_layer_token_embd.weight',k) for k in row]) for row in rows(ids)])
            check['ple']=e
            key=norm((e@w('ple_key').T).reshape(res.shape),w('ple_norm_key').reshape(4,-1))
            q=norm(res,w('ple_norm_query').reshape(4,-1))
            z=(q*key).sum(-1,keepdims=True)/np.sqrt(2048.)
            y=sigmoid(np.sign(z)*np.sqrt(np.maximum(abs(z),1e-6)))*(e@w('ple_value').T)[:,None,:]
            tmp=norm(y,w('ple_norm_conv').reshape(4,-1))
            res+=y+conv(tmp.reshape(count,-1),w('ple_conv1d'),3).reshape(res.shape)
        x,g=hc(res,name+'hc_attn_')
        if l%4!=3:
            proj=x@w('attn_qkv_gate').T
            a=conv(proj[:,:8192],w('ssm_conv1d')).reshape(count,64,128)
            q,k,v=np.split(a,[16,32],axis=1)
            def unit(u):return np.tile(u/np.sqrt((u*u).sum(-1,keepdims=True)+1e-6),(1,2,1))
            q,k=unit(q)/np.sqrt(128.),unit(k)
            b,dt=np.split(x@w('ssm_beta_alpha').T,2,axis=1)
            decay=np.exp(np.logaddexp(0.,dt+tensor(name+'ssm_dt.bias'))*tensor(name+'ssm_a'))
            state=np.zeros((32,128,128))
            result=[]
            for i in range(count):
                state*=decay[i,:,None,None]
                err=sigmoid(b[i,:,None])*(v[i]-(state@k[i,:,:,None]).squeeze(2))
                state+=err[:,:,None]*k[i,:,None,:]
                result.append((state@q[i,:,:,None]).squeeze(2))
            check[f's{l}']=state.astype('f')
            post=norm(np.stack(result),w('ssm_norm')).reshape(count,-1)*sigmoid(proj[:,8192:])
            val=post@w('ssm_out').T
        else:
            q,gates=np.split((x@w('attn_q').T).reshape(count,16,512),2,axis=2)
            q=rotary(norm(q,w('attn_q_norm')))
            k=rotary(norm((x@w('attn_k').T).reshape(count,2,256),w('attn_k_norm')))
            v=(x@w('attn_v').T).reshape(count,2,256)
            k,v=[np.repeat(t.astype('f2').astype('d'),8,axis=1) for t in (k,v)]
            result=[]
            for i in range(count):
                prob=softmax(np.einsum('hd,thd->ht',q[i],k[:i+1])/16)
                result.append(np.einsum('ht,thd->hd',prob,v[:i+1]))
            val=(np.stack(result)*sigmoid(gates)).reshape(count,-1)@w('attn_output').T
        res+=g*val[:,None,:]
        x,g=hc(res,name+'hc_ffn_')
        logits=x@w('ffn_gate_inp').T
        top=np.argsort(-logits,axis=-1)[:,:8]
        check[f'r{l}']=top
        coeff=softmax(np.take_along_axis(logits,top,axis=1))
        y=(silu(x@w('ffn_gate_shexp').T)*(x@w('ffn_up_shexp').T))@w('ffn_down_shexp').T
        y*=sigmoid(x@w('ffn_gate_inp_shexp'))[:,None]
        for j in np.unique(top):
            a,b=np.where(top==j)
            def expert(k):return tensor(name+'ffn_'+k+'_exps.weight',j)
            h=silu(x[a]@expert('gate').T)*(x[a]@expert('up').T)
            y[a]+=coeff[a,b,None]*(h@expert('down').T)
        res+=g*y[:,None,:]
        check[f'x{l}']=res.copy()
        print(l,top[-1],np.linalg.norm(res),time.monotonic()-start,flush=True)
    hidden=hc(res[-1:],'output_hc_',True)[0][0]
    r=ts['output.weight']
    raw=data[0][int(r['absolute_offset']):int(r['absolute_offset'])+int(r['bytes'])].reshape(248320,-1)
    check['logits']=np.concatenate([gguf.dequantize(block,gguf.GGMLQuantizationType.Q6_K).astype('d')@hidden for block in np.array_split(raw,64)])
    np.savez(D/'oracle.npz',**check)
if __name__=='__main__':main([248045,8678,198,24342])
