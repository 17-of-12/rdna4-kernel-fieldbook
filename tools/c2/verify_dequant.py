#!/usr/bin/env python3
"""verify_dequant.py - numeric comparison of the combine kernel's DEQUANTIZED output.

The loom check dialect has no arithmetic (only element-wise comparisons), so it
cannot compute codes * d16 inside a check case. The c25_cmb / c25_cmb_swa cases
therefore (a) gate every stored int8 code byte structurally
(check.expect.close.signed max_distance 1 on the 16x96x32 view), (b) gate the
meta with an approximate, and (c) dump the raw flat output (61440 B =
49152 codes i8 || 12288 meta f32) via check.file.write.npy. This script does
the separate numeric gate on the dequantized values:

    actual = codes_actual * d16_actual
    ref    = codes_ref    * d16_ref
    pass   <=>  |actual - ref| <= 1.5 * d16_ref   (per element)

Tolerance derivation: the in-check gates already permit each code to differ by
at most 1 (1-ulp difference in the kernel's f32 res can flip one code at a
rounding boundary) and d16 to differ by at most one f16 ulp (~1e-3 rel, from a
1-ulp amax difference). Then
    |c_a*d_a - c_r*d_r| <= d_r * (1 + 127 * 1.002e-3) ~ 1.28 * d_r;
we allow 1.5 * d_r. A structural bug (wrong packing, wrong slot, transposed
codes) shows up as distance >> 1.5*d16 on many elements, or as a large
max|delta| relative to the values.

The d16 slot is ALSO checked tightly here (rtol 3e-3) because the in-check meta
approximate uses atol(2.0) — sized for the qsum slot — which is vacuous for
d16 ~ O(0.01-0.1).

usage: verify_dequant.py FIXDIR FOUTDIR [tag ...]   (default tags: cmb cmb_swa)
Exit 0 iff every tag passes.
"""
import sys

import numpy as np


def check_tag(fix, fout, tag):
    flat = np.load(f"{fout}/{tag}_actual_flat.npy")
    assert flat.dtype == np.int8 and flat.shape == (61440,), (flat.dtype, flat.shape)
    ca = flat[:49152].astype(np.int8).reshape(16, 96, 32)
    ma = flat[49152:].view(np.float32).reshape(16, 96, 2)
    cr = np.load(f"{fix}/{tag}_codes_i8.npy").astype(np.int8)
    mr = np.load(f"{fix}/{tag}_meta.npy").astype(np.float32)

    da = ma[..., 0].astype(np.float64)
    dr = mr[..., 0].astype(np.float64)
    qa = ma[..., 1].astype(np.float64)
    qr = mr[..., 1].astype(np.float64)

    # d16 tight: one f16 ulp (~9.8e-4 rel) + 1-ulp amax propagation
    dd = np.abs(da - dr)
    d_tol = 1e-6 + 3e-3 * dr
    d_bad = int((dd > d_tol).sum())

    # dequantized output
    act = ca.astype(np.float64) * da[..., None]
    ref = cr.astype(np.float64) * dr[..., None]
    diff = np.abs(act - ref)
    tol = 1.5 * dr[..., None]
    bad = int((diff > tol).sum())
    # Finiteness first: `abs(x-y) > tol` is False for NaN, so a non-finite value
    # would otherwise slip through every comparison below (review V5 P2-7).
    nonfinite = int((~np.isfinite(flat.view(np.float32)[49152:])).sum()
                    + (~np.isfinite(ca.astype(np.float32))).sum()
                    + (~np.isfinite(cr.astype(np.float32))).sum())
    finite_bad = int((~np.isfinite(da)).sum() + (~np.isfinite(dr)).sum()
                     + (~np.isfinite(qa)).sum() + (~np.isfinite(qr)).sum())
    # d16 is a positive scale; a negative or zero scale is a contract violation.
    scale_bad = int(((da < 0) | (dr < 0)).sum())

    # qsum is DEFINED as the exact integer sum of its own 32 codes (combine
    # accumulates int32 and stores it as f32). That invariant is exact and must be
    # checked per group - a tolerance against the reference says nothing about it.
    qa_should = ca.astype(np.int64).sum(axis=-1).astype(np.float64)
    qr_should = cr.astype(np.int64).sum(axis=-1).astype(np.float64)
    meta_bad = int((qa != qa_should).sum() + (qr != qr_should).sum())

    # Then, separately, actual-vs-reference qsum may differ by code rounding:
    # at most 32 code bytes each off by one.
    qd = np.abs(qa - qr)
    q_bad = int((qd > 32.0).sum())

    print(f"[dequant] {tag}: "
          f"max|delta_dequant|={diff.max():.6g} (tol max {1.5 * float(dr.max()):.6g}) "
          f"dequant_bad={bad}/{diff.size} d16_bad={d_bad}/{dd.size} "
          f"qsum_invariant_bad={meta_bad}/{qa.size} qsum_vs_ref_bad={q_bad}/{qd.size} "
          f"nonfinite={nonfinite} nonfinite_meta={finite_bad} scale_bad={scale_bad}")
    return (bad + d_bad + q_bad + meta_bad + finite_bad + scale_bad + nonfinite) == 0


def selftest():
    """Negative controls: the gate must reject each corruption it claims to catch."""
    import tempfile, os
    rng = np.random.default_rng(7)
    d = tempfile.mkdtemp(); fix, fout = d, d
    codes = rng.integers(-8, 8, size=(16, 96, 32)).astype(np.int8)
    d16 = np.full((16, 96), 0.5, dtype=np.float32)
    qsum = codes.astype(np.int32).sum(axis=-1).astype(np.float32)
    np.save(f"{fix}/t_codes_i8.npy", codes)
    np.save(f"{fix}/t_meta.npy", np.stack([d16, qsum], axis=-1))

    def write(meta_override=None, codes_override=None):
        c = codes if codes_override is None else codes_override
        m = np.stack([d16, qsum], axis=-1) if meta_override is None else meta_override
        flat = np.empty((61440,), dtype=np.int8)
        flat[:49152] = c.reshape(-1)
        flat[49152:] = m.reshape(-1).view(np.int8)
        np.save(f"{fout}/t_actual_flat.npy", flat)

    results = []
    write(); results.append(("clean (must PASS)", check_tag(fix, fout, "t"), True))
    bad_q = np.stack([d16, qsum + 1.0], axis=-1); write(meta_override=bad_q)
    results.append(("qsum != sum(own codes)", check_tag(fix, fout, "t"), False))
    nan_q = np.stack([d16, np.full_like(qsum, np.nan)], axis=-1); write(meta_override=nan_q)
    results.append(("NaN qsum", check_tag(fix, fout, "t"), False))
    nan_d = np.stack([np.full_like(d16, np.nan), qsum], axis=-1); write(meta_override=nan_d)
    results.append(("NaN d16", check_tag(fix, fout, "t"), False))
    neg_d = np.stack([-d16, qsum], axis=-1); write(meta_override=neg_d)
    results.append(("negative d16", check_tag(fix, fout, "t"), False))
    write(codes_override=(codes + 5).astype(np.int8))
    results.append(("codes corrupted", check_tag(fix, fout, "t"), False))
    ok = True
    for name, got, want in results:
        ok &= (got == want)
        print(f"  [selftest] {'PASS' if got == want else 'BROKEN'}  {name}: {'accept' if got else 'reject'}")
    return 0 if ok else 1


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        return selftest()
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    fix, fout = sys.argv[1], sys.argv[2]
    tags = sys.argv[3:] or ["cmb", "cmb_swa"]
    ok = True
    for tag in tags:
        try:
            ok = check_tag(fix, fout, tag) and ok
        except FileNotFoundError as e:
            print(f"[dequant] {tag}: MISSING {e}")
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
