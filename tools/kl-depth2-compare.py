import sys
import numpy as np
VOCAB = 200058
A, B = np.load(sys.argv[1]), np.load(sys.argv[2])
def lsm(x):
    x = x - x.max(); return x - np.log(np.exp(x).sum())
pos = sorted(int(k[1:]) for k in A.files if k in B)
bands = [(0,2048),(2048,8192),(8192,16384),(16384,65536),(65536,200000)]
print("band              n   KL mean   KL p95    KL max   top1")
for lo, hi in bands:
    ks = [f"d{p}" for p in pos if lo <= p < hi]
    kls, ag, ent = [], 0, []
    for k in ks:
        a, b = A[k].astype(np.float64), B[k].astype(np.float64)
        la, lb = lsm(a[:VOCAB]), lsm(b[:VOCAB])
        pa = np.exp(la)
        kls.append(float((pa*(la-lb)).sum()))
        ag += int(a[:VOCAB].argmax() == b[:VOCAB].argmax())
        ent.append(float(-(pa*la).sum()))
    if not kls: continue
    k = np.array(kls)
    print(f"{lo:5d}-{hi:<6d} {len(ks):5d}  {k.mean():9.5f} {np.percentile(k,95):9.5f} {k.max():9.5f}   {100*ag/len(ks):5.1f}%")
