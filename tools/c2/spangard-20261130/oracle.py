#!/usr/bin/env python3
"""SpanGuard oracle: f64 reference of the two span kernels + the gate.

Usage:
    python3 oracle.py <outroot> <manifest.json>

Checks (per config dir cfgA..cfgF under <outroot>):
  1. decision.raw (from spec_dec.json run): new guard == expected,
     old proxy == expected.
  2. body outputs (pm/pl/po from spec_body.json run): the kernel the NEW
     guard routed to must reproduce the f64 reference within tolerance,
     and every region the kernel does not write must still carry the
     0x37 init fill (untouched-region proof).
  3. Counterfactual (spec_l1.json run, configs A and F only): the OLD
     routing's L1 body must FAIL the reference - specifically with
     stale (fill) rows at the tokens the fast body never writes.
  4. Negative control (D-neg/): the one-q-element-perturbed (+0.5) L1 run
     must differ from the clean D body and fail the clean-q reference.

Tolerances (device f32 online softmax + expf<afn> vs f64 closed form):
  pm: exact for -3.40282347e+38 (stored verbatim); else |d| <= 1e-3
  pl: |d| <= 2e-3 * max(ref, 1.0); ref == 0 -> |d| <= 1e-6
  po: per element |d| <= 2e-3 * max(||ref_row||_inf, 1.0)
The stale-row signature is the 0x37373737 fill (~9.3e-6) vs expected
pl >= 1 or pm = neg_inf, so the tolerances are ~1e6x looser than the
defect signal.
"""
import json
import os
import struct
import sys

import numpy as np

from gen_matrix import (BLOCKS, CONFIGS, EXPECTED, POOL, ROWS, T_MAX,
                        metadata_blob)

NEG = np.float32(-3.40282347e+38)
FILL = np.float32(struct.unpack("<f", b"\x37\x37\x37\x37")[0])
PM_ATOL = 1e-3
PL_RTOL = 2e-3
PO_RTOL = 2e-3
ZERO_ATOL = 1e-6
SCALE = 0.08838834764831843  # 1/sqrt(128), the kernel's %scale f32 constant


def e4m3_decode(b):
    s = b >> 7
    e = (b >> 3) & 0xF
    m = b & 7
    if e == 0:
        v = (m / 8.0) * 2.0 ** -6
    elif e == 15 and m == 7:
        v = np.nan
    else:
        v = (1.0 + m / 8.0) * 2.0 ** (e - 7)
    return -v if s else v


def load_shared(root, qpath=None):
    sd = os.path.join(root, "shared")

    def rd(p, dtype, shape):
        a = np.fromfile(p, dtype=dtype)
        assert a.size == int(np.prod(shape)), (p, a.size, shape)
        return a.reshape(shape)

    def load_q(p):
        # view<[%tokens]x24x32x4xf32>, lane l owns dims 4l..4l+3: flat d-contiguous
        a = np.fromfile(p, dtype=np.float32)
        assert a.size == T_MAX * 24 * 128, (p, a.size)
        return a.reshape(T_MAX, 24, 128).astype(np.float64)

    q = load_q(os.path.join(sd, "q.raw") if qpath is None else qpath)
    r = rd(os.path.join(sd, "r.raw"), np.float32, (T_MAX, 24, 16))
    r = r.astype(np.float64)
    rb = rd(os.path.join(sd, "rel_bias.raw"), np.float32, (1024, 16))
    rb = rb.astype(np.float64)
    arena = np.fromfile(os.path.join(sd, "arena.raw"), dtype=np.uint8)
    assert arena.size == 2 * POOL * 1024
    dec = np.vectorize(e4m3_decode, otypes=[np.float64])
    k = dec(arena[:POOL * 1024].reshape(POOL, 8, 128))       # [pos, kh, d]
    v = dec(arena[POOL * 1024: 2 * POOL * 1024].reshape(POOL, 8, 128))
    # identity page map: slot(pos) = pos (verify against the origins bytes)
    orig = np.fromfile(os.path.join(sd, "origins.raw"), dtype=np.uint8)
    recs = orig[:ROWS * 40].view(np.uint64).reshape(ROWS, 5)
    map_off = int(recs[0, 4])
    pagemap = np.frombuffer(orig[map_off: map_off + BLOCKS * 4], dtype=np.uint32)
    assert np.all(pagemap[:POOL // 16] == np.arange(POOL // 16, dtype=np.uint32))
    return dict(q=q, r=r, rb=rb, k=k, v=v)


def token_pos_map(cfg):
    """tok -> pos for every token of the config; asserts no overlap/holes."""
    pos_of = {}
    for s in range(cfg["spans"]):
        for j in range(cfg["lengths"][s]):
            tok = cfg["firsts"][s] + j
            assert tok not in pos_of, ("token overlap", tok)
            assert tok < cfg["t"]
            pos_of[tok] = cfg["starts"][s] + j
    for tok in range(cfg["t"]):
        assert tok in pos_of, ("token not covered by an active span", tok)
    return pos_of


def score_matrix(S_data, pos_of):
    """S[tok, hd, kp] in f64 for kp < pool (the bias term is 0 for kp > pos)."""
    pool = S_data["k"].shape[0]
    t = len(pos_of)
    q = S_data["q"][:t] * SCALE
    r = S_data["r"][:t]
    k = S_data["k"]  # [pos, kh, d]
    # bias row: Rd[tok, hd, dist] = dot(r[tok,hd], rb[dist])
    rd_all = np.einsum("thd,de->the", r, S_data["rb"].T)  # [t, hd, 1024]
    s = np.zeros((t, 24, pool))
    for kh in range(8):
        # head hd uses kv head hd // 3 (the kernel: hd = kh*3 + wave)
        s[:, kh * 3:kh * 3 + 3, :] = np.einsum("tgd,pd->tgp",
                                               q[:, kh * 3:kh * 3 + 3, :],
                                               k[:, kh, :])
    for tok, pos in pos_of.items():
        dist = pos - np.arange(pool)
        idx = np.where((dist >= 0) & (dist < 1024))[0]
        if idx.size:
            s[tok][:, idx] += rd_all[tok][:, dist[idx]]
    return s


def reference(cfg, kernel, S_data):
    """Expected pm/pl/po for every (tok, hd, sp) the kernel writes.

    Returns (written, pm, pl, po) where written is a bool[t, 24, 256]
    mask and pm/pl are f64 [t, 24, 256], po is f64 [t, 24, 256, 128].
    """
    t = cfg["t"]
    spans = cfg["spans"]
    pm = np.full((t, 24, 256), np.nan)
    pl = np.full((t, 24, 256), np.nan)
    po = np.full((t, 24, 256, 128), np.nan)
    written = np.zeros((t, 24, 256), dtype=bool)
    pos_of = token_pos_map(cfg)
    S = score_matrix(S_data, pos_of)
    v = S_data["v"]  # [pos, kh, d]

    for sp in range(spans):
        if sp >= cfg["count"] or cfg["lengths"][sp] <= 0:
            continue
        length = cfg["lengths"][sp]
        start = cfg["starts"][sp]
        first = cfg["firsts"][sp]
        # L1: exactly one token per span (tok_0 = first, pos_0 = start).
        # general: groups of four tokens, tokens beyond the span length drop.
        if kernel == "l1":
            groups = [(0, [(0, start, first)])]
        else:
            groups = []
            for cb in range(0, length, 4):
                members = [(cb + i, start + cb + i, first + cb + i)
                           for i in range(4) if cb + i < length]
                if members:
                    groups.append((cb, members))
        for cb, members in groups:
            pos_0 = members[0][1]
            pos_last = max(m[1] for m in members)
            s_eff = min((pos_0 + 8) // 8, 256)
            n_keys = pos_last + 1
            chunk = (n_keys + s_eff - 1) // s_eff
            for spc in range(256):
                st = min(spc * chunk, n_keys)
                en = min(st + chunk, n_keys)
                for (j, pos, tok) in members:
                    if spc >= s_eff:
                        pm[tok, :, spc] = float(NEG)
                        pl[tok, :, spc] = 0.0
                        po[tok, :, spc, :] = 0.0
                        written[tok, :, spc] = True
                        continue
                    keys = np.arange(st, en)
                    keys = keys[keys <= pos]
                    if keys.size == 0:
                        pm[tok, :, spc] = float(NEG)
                        pl[tok, :, spc] = 0.0
                        po[tok, :, spc, :] = 0.0
                        written[tok, :, spc] = True
                        continue
                    sc = S[tok][:, keys]                        # [24, nkeys]
                    m = sc.max(axis=1)                          # [24]
                    w = np.exp(sc - m[:, None])
                    l = w.sum(axis=1)                           # [24]
                    vv = v[keys]                                # [nkeys, 8, 128]
                    a = np.zeros((24, 128))
                    for kh in range(8):
                        # head hd uses kv head hd // 3 (the kernel: hd = kh*3 + wave)
                        a[kh * 3:kh * 3 + 3] = w[kh * 3:kh * 3 + 3] @ vv[:, kh, :]
                    pm[tok, :, spc] = m
                    pl[tok, :, spc] = l
                    po[tok, :, spc, :] = a
                    written[tok, :, spc] = True
    return written, pm, pl, po


def _first(issues, key, limit):
    return [x for x in issues if x[0] == key][:limit]


def compare(cdir, cfg, kernel, S_data, tag, coverage=None):
    """Compare the run's pm/pl/po against the reference. Returns (ok, report).

    coverage: bool[t,24,256] mask of the region the CORRECT routing writes.
    Defaults to this kernel's own written mask. The stale-row count is taken
    over coverage: for a counterfactual run (the old routing's body) it flags
    the tokens the fast body leaves uncomputed (the defect signature).
    """
    t = cfg["t"]
    dev_pm = (np.fromfile(os.path.join(cdir, "pm.raw"), dtype=np.float32)
              .reshape(T_MAX, 24, 256)[:t].astype(np.float64))
    dev_pl = (np.fromfile(os.path.join(cdir, "pl.raw"), dtype=np.float32)
              .reshape(T_MAX, 24, 256)[:t].astype(np.float64))
    dev_po = (np.fromfile(os.path.join(cdir, "po.raw"), dtype=np.float32)
              .reshape(T_MAX, 24, 256, 128)[:t].astype(np.float64))
    written, pm, pl, po = reference(cfg, kernel, S_data)
    pm, pl, po = pm[:t], pl[:t], po[:t]
    w = written[:t]

    issues = []
    # pm: NEG rows must be bit-exact; else |d| <= PM_ATOL
    neg_row = pm == float(NEG)
    bad_neg = w & neg_row & (dev_pm != float(NEG))
    if bad_neg.any():
        bad = np.argwhere(bad_neg)[:5]
        issues += [("pm-neg", int(r[0]), int(r[1]), int(r[2])) for r in bad]
    finite = w & ~neg_row
    d_pm = np.abs(dev_pm - pm)
    bad_pm = finite & (d_pm > PM_ATOL)
    if bad_pm.any():
        bad = np.argwhere(bad_pm)[:5]
        issues += [("pm", int(r[0]), int(r[1]), int(r[2]),
                    float(dev_pm[r[0], r[1], r[2]]), float(pm[r[0], r[1], r[2]]))
                   for r in bad]
    # pl
    tol_l = np.where(pl > 0, PL_RTOL * np.maximum(pl, 1.0), ZERO_ATOL)
    d_pl = np.abs(dev_pl - pl)
    bad_pl = w & (d_pl > tol_l)
    if bad_pl.any():
        bad = np.argwhere(bad_pl)[:5]
        issues += [("pl", int(r[0]), int(r[1]), int(r[2]),
                    float(dev_pl[r[0], r[1], r[2]]), float(pl[r[0], r[1], r[2]]))
                   for r in bad]
    # po: per-element, tolerance vs the row's max magnitude
    ref_mag = np.max(np.abs(po), axis=3)                    # [t, 24, 256]
    d_a = np.max(np.abs(dev_po - po), axis=3)
    tol_a = PO_RTOL * np.maximum(ref_mag, 1.0)
    bad_po = w[..., None] & (d_a[..., None] > tol_a[..., None])
    bad_po = np.any(bad_po, axis=3)
    if bad_po.any():
        bad = np.argwhere(bad_po)[:5]
        issues += [("po", int(r[0]), int(r[1]), int(r[2]),
                    float(d_a[r[0], r[1], r[2]])) for r in bad]
    # stale rows over the coverage region: the defect signature (a token the
    # correct routing computes is left at the fill value)
    cov = coverage if coverage is not None else w
    n_stale = int(np.count_nonzero(cov & (dev_pl == FILL))) + \
        int(np.count_nonzero(cov & (dev_pm == FILL)))
    stale_at = [tuple(int(x) for x in r)
                for r in np.argwhere(cov & (dev_pl == FILL))[:8]]
    # untouched region must be the fill
    un = ~w
    n_un = int(un.sum())
    if n_un:
        n_dirty = int(np.count_nonzero(un & (dev_pm != FILL))) + \
            int(np.count_nonzero(un & (dev_pl != FILL))) + \
            int(np.count_nonzero(np.any(dev_po != FILL, axis=3) & un))
        if n_dirty:
            issues.append(("untouched", n_dirty))
    # max relative deviation over the written region
    rel = np.zeros_like(dev_pl)
    np.divide(d_pm, np.maximum(np.abs(pm), 1.0), out=rel, where=finite)
    rel_l = d_pl / np.maximum(pl, 1.0)
    rel_a = d_a / np.maximum(ref_mag, 1.0)
    max_dev = float(max(np.max(rel[w]), np.max(rel_l[w]), np.max(rel_a[w]))) \
        if w.any() else 0.0
    ok = not issues
    report = dict(tag=tag, ok=ok, n_written=int(w.sum()), n_untouched=n_un,
                  max_dev=max_dev, n_issues=len(issues), issues=issues[:10],
                  n_stale=n_stale, stale_at=stale_at)
    return ok, report


def run(root):
    manifest = json.load(open(os.path.join(root, "manifest.json")))
    results = {}
    overall = True

    for name, cfg in sorted(CONFIGS.items()):
        S_data = load_shared(root)
        exp = EXPECTED[name]
        rep = {}

        # 1) decision
        dec = struct.unpack("<2i", open(os.path.join(
            root, "cfg" + name, "dec", "decision.raw"), "rb").read())
        rep["decision"] = dict(new=dec[0], old=dec[1],
                               new_ok=dec[0] == exp["new"],
                               old_ok=dec[1] == exp["old"])

        # 2) routed body
        kern = "l1" if exp["body"] == "g_ink_attn_split_span_l1" else "general"
        ok, rep["body"] = compare(os.path.join(root, "cfg" + name, "body"),
                                  cfg, kern, S_data,
                                  "cfg%s body (%s)" % (name, exp["body"]))

        # 3) counterfactual (old routing -> the other body) where it misroutes:
        #    its own written region must compute correctly, but the tokens the
        #    correct routing covers must be left stale (the defect signature)
        if exp["old"] != exp["new"]:
            cfkern = "l1" if exp["old"] == 1 else "general"
            w_cov, _, _, _ = reference(cfg, kern, S_data)
            okc, repc = compare(os.path.join(root, "cfg" + name, "l1"),
                                cfg, cfkern, S_data,
                                "cfg%s counterfactual %s" % (name, cfkern),
                                coverage=w_cov[:cfg["t"]])
            rep["counterfactual"] = repc

        results[name] = rep
        overall &= rep["decision"]["new_ok"] and rep["decision"]["old_ok"] \
            and rep["body"]["ok"]
        if exp["old"] != exp["new"]:
            overall &= rep["counterfactual"]["ok"] \
                and rep["counterfactual"]["n_stale"] > 0

    # 4) negative control: the 1-q-byte-perturbed L1 run must (a) pass
    #    against its OWN (perturbed-q) reference - device + oracle agree -
    #    (b) fail against the CLEAN-q reference, and (c) differ in bytes
    #    from the clean D body. (b)+(c) prove the gate is input-sensitive.
    ndir = os.path.join(root, "Dneg", "body")
    S_data = load_shared(root, qpath=os.path.join(ndir, "q.raw"))
    okn, repn = compare(ndir, CONFIGS["D"], "l1", S_data,
                        "D-neg vs perturbed-q reference")
    S_clean = load_shared(root)
    okn2, _ = compare(ndir, CONFIGS["D"], "l1", S_clean,
                      "D-neg vs clean-q reference")
    neg_body = open(os.path.join(ndir, "po.raw"), "rb").read()
    clean_body = open(os.path.join(root, "cfgD", "body", "po.raw"),
                      "rb").read()
    repn["passes_own_reference"] = okn
    repn["differs_from_clean"] = neg_body != clean_body
    repn["fails_clean_reference"] = not okn2
    results["D-neg"] = repn
    overall &= (repn["passes_own_reference"] and repn["differs_from_clean"]
                and repn["fails_clean_reference"])

    print(json.dumps(results, indent=1, default=str))
    print("GATE: %s" % ("PASS" if overall else "FAIL"))
    return 0 if overall else 1


def naive_reference(cfg, kernel, S_data, pool):
    """Line-by-line mirror of the kernel IR (independent of reference()).

    Closed form per chunk (m = max score, l = sum exp(s-m), a = sum
    v*exp(s-m)); the device's online recurrence differs only by f32
    rounding, so this cross-checks the vectorized reference at 1e-9.
    """
    import math as _m
    q = S_data["q"]
    r = S_data["r"]
    rb = S_data["rb"]
    K = S_data["k"]
    V = S_data["v"]
    NEGv = float(NEG)  # the f32 constant upcast (bit-exact comparison target)
    out = {}
    for sp in range(cfg["spans"]):
        if sp >= cfg["count"] or cfg["lengths"][sp] <= 0:
            continue
        L = cfg["lengths"][sp]
        start = cfg["starts"][sp]
        first = cfg["firsts"][sp]
        # L1: exactly one token per span; general: groups of four.
        if kernel == "l1":
            groups = [(0, 1)]
        else:
            groups = [(cb, min(4, L - cb)) for cb in range(0, L, 4)]
        for cb, nmem in groups:
            pos_0 = start + cb
            pos_last = start + cb + (nmem - 1)
            s_eff = min((pos_0 + 8) // 8, 256)
            n_keys = pos_last + 1
            chunk = (n_keys + s_eff - 1) // s_eff
            for i in range(nmem):
                tok = first + cb + i
                pos = start + cb + i
                for hd in range(24):
                    kh = hd // 3
                    for spc in range(256):
                        st = min(spc * chunk, n_keys)
                        en = min(st + chunk, n_keys)
                        if spc >= s_eff or st >= en:
                            out[(tok, hd, spc)] = (NEGv, 0.0, [0.0] * 128)
                            continue
                        scores = []
                        keys = []
                        for kp in range(st, en):
                            if kp > pos:
                                continue
                            s = 0.0
                            for d in range(128):
                                s += SCALE * q[tok, hd, d] * K[kp, kh, d]
                            dist = pos - kp
                            if dist < 1024:
                                for j in range(16):
                                    s += r[tok, hd, j] * rb[dist, j]
                            scores.append(s)
                            keys.append(kp)
                        if not scores:
                            out[(tok, hd, spc)] = (NEGv, 0.0, [0.0] * 128)
                            continue
                        m = max(scores)
                        l = 0.0
                        a = [0.0] * 128
                        for s, kp in zip(scores, keys):
                            w = _m.exp(s - m)
                            l += w
                            for d in range(128):
                                a[d] += V[kp, kh, d] * w
                        out[(tok, hd, spc)] = (m, l, a)
    return out


def selftest():
    """Cross-check the vectorized reference() against the naive line-by-line
    mirror on small synthetic configs (both kernels)."""
    import random
    rng = random.Random(20261130)
    pool = 64
    t = 6  # rows in S_data (s3 needs 5 tokens)
    q = np.array([rng.uniform(-1, 1) for _ in range(t * 24 * 128)]) \
        .reshape(t, 24, 128)
    r = np.array([rng.uniform(-1, 1) for _ in range(t * 24 * 16)]) \
        .reshape(t, 24, 16)
    rb = np.array([rng.uniform(-1, 1) for _ in range(1024 * 16)]) \
        .reshape(1024, 16)
    K = np.array([rng.uniform(-1, 1) for _ in range(pool * 8 * 128)]) \
        .reshape(pool, 8, 128)
    V = np.array([rng.uniform(-1, 1) for _ in range(pool * 8 * 128)]) \
        .reshape(pool, 8, 128)
    S_data = dict(q=q, r=r, rb=rb, k=K, v=V)
    cfs = {
        # (spans, count, lengths, starts, rows, firsts, t)
        "s1": dict(spans=1, count=1, lengths=[1], starts=[3],
                   rows=[0], firsts=[0], t=1),
        "s2": dict(spans=2, count=2, lengths=[1, 2], starts=[5, 9],
                   rows=[0, 1], firsts=[0, 1], t=3),
        "s3": dict(spans=2, count=1, lengths=[5, 0], starts=[2, 0],
                   rows=[0, 1], firsts=[0, 3], t=5),  # t=5 > T_MAX? see below
    }
    bad = 0
    for cname, cfg in cfs.items():
        for kernel in ("general", "l1"):
            tt = cfg["t"]
            # pad S_data to t rows (reference only indexes < t)
            ref = reference(dict(cfg), kernel, S_data)
            naive = naive_reference(cfg, kernel, S_data, pool)
            written, pm, pl, po = ref
            for (tok, hd, spc), (m, l, a) in naive.items():
                if not written[tok, hd, spc]:
                    print("SELFTEST FAIL %s/%s: (tok %d hd %d sp %d) not "
                          "marked written" % (cname, kernel, tok, hd, spc))
                    bad += 1
                    continue
                if abs(pm[tok, hd, spc] - m) > 1e-9 * max(1.0, abs(m)) or \
                        abs(pl[tok, hd, spc] - l) > 1e-9 * max(1.0, l) or \
                        float(np.max(np.abs(po[tok, hd, spc] - np.array(a)))) \
                        > 1e-9 * max(1.0, float(np.max(np.abs(a)))):
                    print("SELFTEST FAIL %s/%s: (tok %d hd %d sp %d) "
                          "pm %.10g vs %.10g  pl %.10g vs %.10g" %
                          (cname, kernel, tok, hd, spc,
                           pm[tok, hd, spc], m, pl[tok, hd, spc], l))
                    bad += 1
            # written mask must be exactly the naive key set (per tok/hd/spc)
            for tok in range(tt):
                for hd in range(24):
                    for spc in range(256):
                        if written[tok, hd, spc] != ((tok, hd, spc) in naive):
                            print("SELFTEST FAIL %s/%s: written mismatch at "
                                  "(tok %d hd %d sp %d)" %
                                  (cname, kernel, tok, hd, spc))
                            bad += 1
    # note: cfg s3 has t=5 but the buffers in reference() are sized from
    # cfg["t"] itself, so no T_MAX applies here; token_pos_map asserts the
    # coverage invariant.
    if bad:
        print("SELFTEST: %d mismatches" % bad)
        return 1
    print("SELFTEST: reference() matches the naive IR mirror on 3 configs x "
          "2 kernels (pm/pl/po + written mask, 1e-9)")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        sys.exit(selftest())
    sys.exit(run(sys.argv[1]))
