"""Estimate the effect of pooling unrelated calibration corpora. Diagnostic only."""
import numpy as np
from shared150 import shared


def prior(label):
    h = np.fromfile("results/"+label+"/routing.bin",np.int32)
    assert h[0]==0x52545134 and h[1]==1
    counts = h[3:].reshape(40,256)
    assert (counts.sum(axis=1)==8*h[2]).all()
    return counts/(8*h[2])


a = prior("v4-answers")
for other in ("v4-codeprior","v3-calibrate"):
    b = prior(other)
    for ratio in (0,.1,.25,.5,.75,1):
        p = (1-ratio)*a+ratio*b
        print(other,ratio,"pooled initial rank MB/step",shared(215,.999,16,p,p,True))
