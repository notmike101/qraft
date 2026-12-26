"""Optimistic bandwidth model on causal teacher-forced 150K trajectories.

Models a fixed width verifier. All rows are charged even after a rejection.
After a mismatch these recorded routes are a proxy for unobserved draft routes.
No access file, reference token or match length enters serving.
"""
import csv
import pathlib
import re
import sys
import numpy as np
from locality import weights

root = pathlib.Path('results')
rate = 305.351
probe = (root/'probe.txt').read_text()
gbps = float(re.search(r'stream .*?us ([\d.]+)',probe)[1])
with (root/'active.csv').open() as f:
    active = {r['role']:int(r['active_bytes']) for r in csv.DictReader(f)}
assert active['experts'] == weights.sum()*8
# Compact router stores original BF16-representable F32 values in two bytes.
dense = active['total'] - active['experts'] - active['router']//2
state = 2*4*(30*32*128*128+30*8192*3+8192*9+11*512)
index = 37500*256*10
def ids(name):
    return [line for line in (root/name/'log.txt').read_text().splitlines()
            if line.startswith(('prompt_ids ', 'generated_ids '))]
assert ids('v2-interleave') == ids('v2-control') == ids('v2-taps')
access = [np.fromfile(root/'v2-interleave'/f'access-{i}',dtype=np.int32).reshape(-1,5440)
          for i in range(6)]
assert sum(len(x)-1 for x in access) == 2125
# Distinct routed expert and KV page counts for every possible starting anchor.
def traffic(a,b):
    routes = a[:,:320].reshape(-1,40,8)
    pages = a[:,320:].reshape(-1,10,512)
    assert routes.min()>=0 and routes.max()<256 and pages.min()>=0 and pages.max()<37628
    def distinct(arr, offset):
        src=np.concatenate([arr,np.repeat(arr[-1:],b-1,axis=0)])
        z=np.concatenate([src[t:t+len(arr)] for t in range(b)],axis=-1)
        z.sort(axis=-1)
        # Repeat the final row to pad short blocks. Ignore duplicate entries.
        return (1+np.count_nonzero(np.diff(z,axis=-1),axis=-1)) @ offset
    return np.stack((distinct(routes,weights),distinct(pages,np.full(10,8192))),axis=-1)
def main():
    cases = {}
    for line in (root/sys.argv[1]).read_text(encoding='utf-8-sig').splitlines():
        head, match = line.split(' prefix ')
        seed, temp = head.split()[:2]
        i=int(seed.split('=')[1])-16
        values=list(map(int,match.split()))
        assert len(values)==len(access[i])-1 and min(values)>=0 and max(values)<=7
        table=cases.setdefault(temp.split('=')[1],{})
        assert i not in table
        table[i]=values
    out = csv.writer(sys.stdout,lineterminator='\n')
    out.writerow('width draft_T rounds visible_per_round experts_MB kv_MB ideal_ms max_ms_for_goal slack_ms ideal_tps'.split())
    for b in range(1,9):
        cost=[traffic(a,b) for a in access]
        for key,table in sorted(cases.items()):
            rounds = 0
            total = np.zeros(2,np.int64)
            for i in range(6):
                j=0
                while j<len(table[i]):
                    total+=cost[i][j]
                    j+=min(b,table[i][j]+1)
                    rounds+=1
            commits=2125/rounds
            mb=total/(rounds*1e6)
            ms=((dense+state+index)/1e6+sum(mb))/gbps
            limit=1000*commits/rate
            out.writerow([b,key,rounds,*[round(v,4) for v in
                          (commits,*mb,ms,limit,limit-ms,1000*commits/ms)]])
if __name__=='__main__':
    main()
