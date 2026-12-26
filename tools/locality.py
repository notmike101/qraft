"""Analyze original ordered QSA block IDs and MoE decisions, never feed future IDs to inference."""
import pathlib, sys, numpy as np
# Packed size of an entire routed expert in each layer.
weights=np.array([1900544]*16+[2039808]*8+[2301952]*16)
# First two tensors Q4_K or Q5_K, down projection Q5_K or Q6_K.
assert weights.sum()*256==21390950400
def profile(data):
    length=len(data)
    experts=data[:,:320].reshape(-1,40,8)
    kv=data[:,320:].reshape(-1,10,512)
    assert np.all((experts>=0)&(experts<256))
    assert np.all(np.diff(kv,axis=2)>0) and kv.max()<37628
    # Top-N static expert placement chosen with hindsight is diagnostic only.
    counts=np.array([np.bincount(experts[:,l].ravel(),minlength=256) for l in range(40)])
    print('steps',length,'mean distinct experts/layer',np.count_nonzero(counts)/40)
    for slots in [203,212,224,232,240,248,256]:
        missed=np.sort(counts,axis=1)[:,:256-slots].sum(axis=1)
        print('offline best static uniform slots',slots,'MB/step',round(float(weights@missed)/length/1e6,3))
    # Simulate a per-layer LRU. The entire current selection is pinned through the step.
    for cap in [512,1024,2048,4096,8192]:
        faults=0
        import collections
        for layer in range(10):
            seen=collections.OrderedDict()
            for row in kv[:,layer].tolist():
                for key in row:
                    if key in seen:seen.move_to_end(key)
                    else:
                        faults+=1
                        seen[key]=1
                while len(seen)>cap:seen.popitem(last=False)
        print('KV LRU pages/layer',cap,'size MB',round(cap*81920/1e6,2),'transfer MB/step',round(faults*8192/length/1e6,3))
if __name__=='__main__':
    for path in sys.argv[1:]:
        print(path)
        profile(np.fromfile(path,dtype=np.int32).reshape(-1,5440))
