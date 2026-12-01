import sys, numpy as np
def load(p):
    z = np.load(p); keys = sorted(z.files, key=lambda k: int(k[1:]))
    return np.stack([z[k].astype(np.float64) for k in keys]), np.array([int(k[1:]) for k in keys])
La, pa = load(sys.argv[1]); Lb, pb = load(sys.argv[2])
n = min(len(La), len(Lb)); La, Lb, pa = La[:n], Lb[:n], pa[:n]
def lsm(x):
    m = x.max(1, keepdims=True); s = x - m
    return s - np.log(np.exp(s).sum(1, keepdims=True))
Pa, Pb = lsm(La), lsm(Lb)
full  = (np.exp(Pa) * (Pa - Pb)).sum(1)
mask  = Pa > -16.0
trunc = (np.exp(Pa) * (Pa - Pb) * mask).sum(1)
same  = (La.argmax(1) == Lb.argmax(1))
dp    = (np.exp(Pb.max(1)) - np.exp(Pa.max(1))) * 100
print(f"positions {n}  depth {pa.min()}..{pa.max()}")
print(f"  full-vocab KL      mean {full.mean():.6f}  p95 {np.percentile(full,95):.6f}  max {full.max():.6f}")
print(f"  trunc KL (llama.cpp rule) mean {trunc.mean():.6f}  p95 {np.percentile(trunc,95):.6f}  min {trunc.min():.6f}")
print(f"  same top token     {100*same.mean():.3f}%   ({same.sum()}/{n})")
print(f"  RMS delta p        {np.sqrt(np.mean(dp**2)):.3f}%   med {np.median(dp):.4f}%  99.9pct {np.percentile(dp,99.9):.3f}%")
print(f"  full / trunc       {full.mean()/trunc.mean():.1f}x" if trunc.mean()!=0 else "  full / trunc: n/a")
