#!/usr/bin/env python3
"""C9: does kv-quantization divergence grow along a decode trajectory?

Compares two arms' captured logits position-by-position, keeping the sign convention that arm A is
the reference (f16). Reports, binned by position inside the trajectory: KL, same-top-token rate, and
the NLL gap (NLL_ref - NLL_arm) on the trajectory text. A growing KL / NLL gap is the accumulation
effect; a flat one means our earlier teacher-forced numbers generalise to decoding.

usage: c9-analyze.py F16.npz FP8.npz --prefix-tokens N
"""
import sys
import numpy as np

a_p, b_p = sys.argv[1], sys.argv[2]
prefix = int(sys.argv[sys.argv.index("--prefix-tokens") + 1]) if "--prefix-tokens" in sys.argv else 0

def load(p):
    z = np.load(p)
    ks = sorted(z.files, key=lambda k: int(k[1:]))
    return {int(k[1:]): z[k].astype(np.float64) for k in ks}

A, B = load(a_p), load(b_p)
pos = sorted(set(A) & set(B))
traj = [p for p in pos if p - prefix >= 1 and p <= prefix + 10**9]
print(f"positions: {len(pos)} total, {len(traj)} inside trajectory (prefix {prefix})")

def lsm(x):
    m = x.max(1, keepdims=True); s = x - m
    return s - np.log(np.exp(s).sum(1, keepdims=True))

bins = [(0, 256), (256, 512), (512, 1024), (1024, 4096), (4096, 10**9)]
print(f"\n{'traj bin':>12} {'n':>4} {'KL mean':>10} {'KL p95':>9} {'top1':>7} {'dNLL mean':>10}")
for lo, hi in bins:
    sel = [p for p in traj if lo <= p - prefix < hi]
    if not sel:
        continue
    kls, same, dnll = [], [], []
    for p in sel:
        Pa, Pb = lsm(A[p][None, :]), lsm(B[p][None, :])
        tok = p - 1  # captured row predicts the token at index p
        kls.append(float((np.exp(Pa) * (Pa - Pb)).sum()))
        same.append(int(A[p].argmax() == B[p].argmax()))
        dnll.append(float(-Pa[0, tok] + Pb[0, tok]))  # NLL_ref - NLL_arm on the actual token
    print(f"{f'{lo}-{hi}':>12} {len(sel):>4} {np.mean(kls):>10.4f} {np.percentile(kls,95):>9.4f} "
          f"{100*np.mean(same):>6.1f}% {np.mean(dnll):>10.4f}")

allkl = [float((np.exp(lsm(A[p][None,:])) * (lsm(A[p][None,:]) - lsm(B[p][None,:]))).sum()) for p in traj]
print(f"\ntrajectory overall: KL mean {np.mean(allkl):.4f}, max {np.max(allkl):.4f}, n={len(traj)}")
for p in traj[:6]:
    print(f"  first positions: depth {p} top1_same={A[p].argmax()==B[p].argmax()}")
