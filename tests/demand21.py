"""Exercise cache accounting before collecting a long live trace."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import numpy as np
from demand21 import farthest
from expert13 import load, prefill, simulate

if not __debug__: raise RuntimeError("enable assertions")
seq,cap,cost,observed=load(Path("results/v13-routes.bin"))
prior,_=prefill()
replay=simulate(seq,cap,prior)
assert np.array_equal(replay,observed)
oracle=farthest(seq,cap,prior,0)
assert np.all(oracle.sum(0)<=replay.sum(0))
print("Archived stream/layer counts",observed.size,"fills",replay.sum(),"offline",oracle.sum())
# With only one empty expert at entry a demand for it must evict one.
# A later reference to all 255 initially resident IDs forces a second miss.
prior=np.tile(np.arange(256,0,-1,dtype=float),(40,1))
prior/=prior.sum(1)[:,None]
cap=np.full(40,255)
blocks=np.zeros((5,40,256),np.uint8)
blocks[0,:,255]=1
for k in range(4):
    blocks[k+1,:,64*k:min(255,64*(k+1))]=1
test=farthest([blocks[:1],blocks[1:]],cap,prior,96)
assert np.all(test==1)
print("Known grouped requests and protected set passed")
